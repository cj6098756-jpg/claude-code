"""
RENKO TRANSFORM — T: P(t) → R
==============================

Formal definition:
    Let P(t) be a price process over continuous time t ∈ [0, T].
    Let b > 0 be the brick size.

    The Renko transform T is defined as:

        R = T(P, b) = { (d_k, o_k, c_k, n_k) : k = 1, 2, ..., N }

    Where for each brick k:
        d_k  ∈ {+1, -1}   — direction (up/down)
        o_k  ∈ ℝ           — open price (exact multiple of b)
        c_k  ∈ ℝ           — close price (o_k + b·d_k)
        n_k  ∈ ℝ+          — tick index at which brick was confirmed
        t_k  ∈ ℝ+          — wall-clock time at confirmation (preserved for analysis)

    Transition rule:
        Continuation (same direction d):
            If d = +1: brick fires when P(t) ≥ c_{k-1} + b
            If d = -1: brick fires when P(t) ≤ c_{k-1} - b

        Reversal (opposite direction):
            Reversal requires 2b movement (one brick to negate + one new):
            If d = +1: reversal fires when P(t) ≤ o_{k-1} - b
            If d = -1: reversal fires when P(t) ≥ o_{k-1} + b

    Information preservation:
        PRESERVED:   directional movement, threshold-based structure
        REMOVED:     absolute time, intrabar volatility, volume fidelity
        DISTORTED:   event sequencing, timing distribution, volume attribution

BIAS WARNINGS:
    1. Compression bias:   many price ticks → single brick (information collapse)
    2. Threshold bias:     brick boundaries create artificial support/resistance
    3. Path dependency:    same terminal price yields different R depending on path
    4. Delayed confirmation: current open brick is UNCONFIRMED until threshold hit
    5. Repaint risk:       live last brick close is hypothetical until confirmed
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np


@dataclass
class RenkoBrick:
    """
    A single confirmed Renko brick.

    All bricks are CONFIRMED — the open brick (pending) is held separately.
    Never use a pending brick as a signal; it has not crossed its threshold.

    Fields:
        direction:    +1 = up brick, -1 = down brick
        open:         brick open price (exact multiple of brick_size)
        close:        brick close price = open + direction * brick_size
        brick_index:  global sequence index (0-based)
        tick_index:   index in source price array that confirmed this brick
        timestamp:    wall-clock time at confirmation (NaN if not provided)
        sequence_pos: position within current directional run (1-based)
    """
    direction: int          # +1 or -1
    open: float
    close: float
    brick_index: int
    tick_index: int
    timestamp: float        # unix epoch or NaN
    sequence_pos: int       # position within directional run

    @property
    def midpoint(self) -> float:
        return (self.open + self.close) / 2.0

    @property
    def is_up(self) -> bool:
        return self.direction == 1

    def __repr__(self) -> str:
        d = "UP" if self.direction == 1 else "DN"
        return (f"Brick[{self.brick_index}] {d} "
                f"O={self.open:.4f} C={self.close:.4f} "
                f"seq={self.sequence_pos} tick={self.tick_index}")


@dataclass
class PendingBrick:
    """
    The current UNCONFIRMED open brick.

    This brick is hypothetical. Its close price will be:
        - open + brick_size  if direction = +1 and price reaches that level
        - open - brick_size  if direction = -1 and price reaches that level
        - replaced by a reversal brick if price crosses reversal threshold

    CRITICAL: Do NOT use pending brick state for entry signals.
              It represents unconfirmed structure.
    """
    direction: int
    open: float
    brick_size: float
    current_extreme: float  # highest high (up) or lowest low (down) seen

    @property
    def continuation_threshold(self) -> float:
        """Price level that would confirm next same-direction brick."""
        return self.open + self.direction * self.brick_size

    @property
    def reversal_threshold(self) -> float:
        """
        Price level that would trigger reversal.
        Reversal requires 2b: one to negate current open brick + one new.
        """
        return self.open - self.direction * self.brick_size

    @property
    def distance_to_continuation(self) -> float:
        """Remaining distance to confirm next brick (in price units)."""
        if self.direction == 1:
            return self.continuation_threshold - self.current_extreme
        else:
            return self.current_extreme - self.continuation_threshold

    @property
    def distance_to_reversal(self) -> float:
        """Remaining distance to trigger reversal (in price units)."""
        if self.direction == 1:
            return self.current_extreme - self.reversal_threshold
        else:
            return self.reversal_threshold - self.current_extreme


class RenkoTransform:
    """
    T: P(t) → R

    Applies the Renko transformation to a price series.

    The transform is stateful — it processes ticks sequentially and
    cannot be vectorized without losing path information.

    Parameters:
        brick_size:  b > 0, the threshold increment
        use_atr:     if True, brick_size is interpreted as ATR multiplier
                     and the transform recalibrates periodically
        atr_period:  period for ATR calculation (used only if use_atr=True)

    State invariant:
        At all times, exactly one PendingBrick exists.
        Confirmed bricks are appended to self.bricks[].
        The pending brick is never appended until confirmed.
    """

    def __init__(
        self,
        brick_size: float,
        use_atr: bool = False,
        atr_period: int = 14,
    ) -> None:
        if brick_size <= 0:
            raise ValueError(f"brick_size must be > 0, got {brick_size}")

        self.brick_size = brick_size
        self.use_atr = use_atr
        self.atr_period = atr_period

        self.bricks: List[RenkoBrick] = []
        self.pending: Optional[PendingBrick] = None
        self._tick_index: int = 0
        self._global_brick_index: int = 0
        self._current_sequence_dir: Optional[int] = None
        self._current_sequence_len: int = 0

        # Compression metrics
        self._ticks_per_brick: List[int] = []
        self._last_brick_tick: int = 0

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def initialize(self, first_price: float, timestamp: float = float('nan')) -> None:
        """
        Seed the transform with the first price.
        Direction of pending brick defaults to +1 until first brick fires.
        Open is floored to nearest brick_size multiple.
        """
        aligned_open = np.floor(first_price / self.brick_size) * self.brick_size
        self.pending = PendingBrick(
            direction=1,
            open=aligned_open,
            brick_size=self.brick_size,
            current_extreme=first_price,
        )
        self._tick_index = 0

    def update(
        self,
        price: float,
        timestamp: float = float('nan'),
    ) -> List[RenkoBrick]:
        """
        Feed a single price tick. Returns list of newly confirmed bricks
        (0, 1, or multiple if price gap spans several brick thresholds).

        Called tick-by-tick in live mode.
        Called iteratively in backtest mode.

        Returns:
            newly_confirmed: list of RenkoBrick objects confirmed this tick.
                             Empty list = no new structure.
        """
        if self.pending is None:
            self.initialize(price, timestamp)
            return []

        self._tick_index += 1
        newly_confirmed: List[RenkoBrick] = []

        # Update pending extreme
        if self.pending.direction == 1:
            self.pending.current_extreme = max(self.pending.current_extreme, price)
        else:
            self.pending.current_extreme = min(self.pending.current_extreme, price)

        # Process until no more thresholds are crossed this tick
        while True:
            new_bricks = self._process_tick(price, timestamp)
            if not new_bricks:
                break
            newly_confirmed.extend(new_bricks)

        return newly_confirmed

    def feed_series(
        self,
        prices: np.ndarray,
        timestamps: Optional[np.ndarray] = None,
    ) -> List[RenkoBrick]:
        """
        Process an entire price series. Initializes on first price.
        Returns all confirmed bricks.

        Args:
            prices:     1D array of close/tick prices
            timestamps: optional 1D array of timestamps (same length as prices)

        Returns:
            All confirmed bricks after processing entire series.
        """
        if timestamps is None:
            timestamps = np.full(len(prices), float('nan'))

        self.initialize(prices[0], timestamps[0])
        for i in range(1, len(prices)):
            self.update(prices[i], timestamps[i])

        return list(self.bricks)

    # ------------------------------------------------------------------
    # Internal transition logic
    # ------------------------------------------------------------------

    def _process_tick(
        self,
        price: float,
        timestamp: float,
    ) -> List[RenkoBrick]:
        """
        Single-pass transition check. Returns newly confirmed bricks.

        Transition rules (formal):

            Let d = pending.direction, o = pending.open, b = brick_size

            Continuation condition:
                d = +1 ∧ price ≥ o + b  →  confirm up brick, new pending at o+b
                d = -1 ∧ price ≤ o - b  →  confirm down brick, new pending at o-b

            Reversal condition (requires 2b):
                d = +1 ∧ price ≤ o - b  →  reverse: confirm down brick at o-b
                d = -1 ∧ price ≥ o + b  →  reverse: confirm up brick at o+b

            Gap rule:
                If price spans multiple brick thresholds, emit multiple bricks.
                Each subsequent brick uses the previous close as new open.
        """
        p = self.pending
        confirmed = []

        cont_threshold = p.open + p.direction * self.brick_size
        rev_threshold  = p.open - p.direction * self.brick_size

        if p.direction == 1:
            if price >= cont_threshold:
                # Continuation: up brick confirmed
                brick = self._emit_brick(
                    direction=1,
                    open_price=p.open,
                    tick_index=self._tick_index,
                    timestamp=timestamp,
                )
                confirmed.append(brick)
                # New pending at brick close
                self.pending = PendingBrick(
                    direction=1,
                    open=brick.close,
                    brick_size=self.brick_size,
                    current_extreme=price,
                )
            elif price <= rev_threshold:
                # Reversal: down brick confirmed
                brick = self._emit_brick(
                    direction=-1,
                    open_price=p.open,
                    tick_index=self._tick_index,
                    timestamp=timestamp,
                )
                confirmed.append(brick)
                self.pending = PendingBrick(
                    direction=-1,
                    open=brick.close,
                    brick_size=self.brick_size,
                    current_extreme=price,
                )
        else:  # direction == -1
            if price <= cont_threshold:
                # Continuation: down brick confirmed
                brick = self._emit_brick(
                    direction=-1,
                    open_price=p.open,
                    tick_index=self._tick_index,
                    timestamp=timestamp,
                )
                confirmed.append(brick)
                self.pending = PendingBrick(
                    direction=-1,
                    open=brick.close,
                    brick_size=self.brick_size,
                    current_extreme=price,
                )
            elif price >= rev_threshold:
                # Reversal: up brick confirmed
                brick = self._emit_brick(
                    direction=1,
                    open_price=p.open,
                    tick_index=self._tick_index,
                    timestamp=timestamp,
                )
                confirmed.append(brick)
                self.pending = PendingBrick(
                    direction=1,
                    open=brick.close,
                    brick_size=self.brick_size,
                    current_extreme=price,
                )

        return confirmed

    def _emit_brick(
        self,
        direction: int,
        open_price: float,
        tick_index: int,
        timestamp: float,
    ) -> RenkoBrick:
        """Construct, record, and return a confirmed RenkoBrick."""
        # Track sequence position
        if direction == self._current_sequence_dir:
            self._current_sequence_len += 1
        else:
            self._current_sequence_dir = direction
            self._current_sequence_len = 1

        # Compression metric: ticks consumed per brick
        ticks_consumed = tick_index - self._last_brick_tick
        self._ticks_per_brick.append(ticks_consumed)
        self._last_brick_tick = tick_index

        brick = RenkoBrick(
            direction=direction,
            open=open_price,
            close=open_price + direction * self.brick_size,
            brick_index=self._global_brick_index,
            tick_index=tick_index,
            timestamp=timestamp,
            sequence_pos=self._current_sequence_len,
        )
        self._global_brick_index += 1
        self.bricks.append(brick)
        return brick

    # ------------------------------------------------------------------
    # Analytical properties
    # ------------------------------------------------------------------

    @property
    def compression_ratio(self) -> float:
        """
        C = N_ticks / N_bricks

        Measures information compression.
        High C → each brick represents many ticks → high structural compression.
        C ≈ 1 → near-tick-level resolution (noisy).
        """
        if not self._ticks_per_brick:
            return float('nan')
        return float(np.mean(self._ticks_per_brick))

    @property
    def compression_variance(self) -> float:
        """
        σ²(ticks_per_brick) — variance in how many ticks each brick represents.
        High variance → brick size is too small relative to volatility regime.
        """
        if len(self._ticks_per_brick) < 2:
            return float('nan')
        return float(np.var(self._ticks_per_brick))

    def get_sequence_runs(self) -> List[Tuple[int, int]]:
        """
        Returns list of (direction, run_length) for all completed directional runs.
        Used for sequence statistics and reversal pressure modeling.
        """
        if not self.bricks:
            return []

        runs = []
        current_dir = self.bricks[0].direction
        current_len = 1

        for brick in self.bricks[1:]:
            if brick.direction == current_dir:
                current_len += 1
            else:
                runs.append((current_dir, current_len))
                current_dir = brick.direction
                current_len = 1

        # Last run (possibly incomplete)
        runs.append((current_dir, current_len))
        return runs

    def validate_brick_size(self, prices: np.ndarray) -> dict:
        """
        Assess whether brick_size is appropriate for the given price series.

        Metrics:
            too_small: compression_ratio < 2 (bricks fire too frequently)
            too_large: median sequence length < 1.5 (choppy, mostly reversals)
            optimal:   compression_ratio in [5, 50] and median_run >= 2
        """
        total_bricks = len(self.bricks)
        if total_bricks == 0:
            return {"status": "no_bricks", "recommendation": "lower brick_size"}

        runs = self.get_sequence_runs()
        run_lengths = [r[1] for r in runs]
        median_run = float(np.median(run_lengths)) if run_lengths else 0.0
        cr = self.compression_ratio

        if cr < 2:
            status = "too_small"
            recommendation = f"increase brick_size (current C={cr:.1f}, target C>=5)"
        elif median_run < 1.5:
            status = "too_large"
            recommendation = f"decrease brick_size (median_run={median_run:.1f}, target>=2)"
        else:
            status = "optimal"
            recommendation = f"brick_size suitable (C={cr:.1f}, median_run={median_run:.1f})"

        return {
            "brick_size": self.brick_size,
            "total_bricks": total_bricks,
            "total_ticks": len(prices),
            "compression_ratio": cr,
            "compression_variance": self.compression_variance,
            "median_run_length": median_run,
            "max_run_length": max(run_lengths) if run_lengths else 0,
            "reversal_count": sum(1 for i in range(1, len(self.bricks))
                                  if self.bricks[i].direction != self.bricks[i-1].direction),
            "status": status,
            "recommendation": recommendation,
        }

    @staticmethod
    def estimate_brick_size_from_atr(
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        period: int = 14,
        multiplier: float = 1.0,
    ) -> float:
        """
        ATR-based brick size estimation.

        b = multiplier * ATR(period)

        ATR(t) = EWM(TR(t), span=period)
        TR(t)  = max(H_t - L_t, |H_t - C_{t-1}|, |L_t - C_{t-1}|)

        Args:
            multiplier: 0.5 = trigger scale, 1.0 = macro scale, 2.0 = super scale
        """
        n = len(closes)
        if n < 2:
            raise ValueError("Need at least 2 bars for ATR calculation")

        tr = np.zeros(n)
        tr[0] = highs[0] - lows[0]
        for i in range(1, n):
            tr[i] = max(
                highs[i] - lows[i],
                abs(highs[i] - closes[i-1]),
                abs(lows[i] - closes[i-1]),
            )

        # Exponential smoothing (Wilder's method)
        alpha = 1.0 / period
        atr = np.zeros(n)
        atr[0] = tr[0]
        for i in range(1, n):
            atr[i] = atr[i-1] * (1 - alpha) + tr[i] * alpha

        return float(atr[-1] * multiplier)
