"""
RENKO STATE MODEL — S(t)
=========================

Formal state definition:

    S(t) = (d, n, L, E, RP, PD, V)

    d   ∈ {+1, -1}     direction of current brick run
    n   ∈ ℕ             global brick index (monotonic counter)
    L   ∈ ℕ             sequence length: consecutive bricks in direction d
    E   ∈ ℝ+            expansion rate: bricks per unit time in current run
    RP  ∈ [0, 1]        reversal pressure: normalized proximity to reversal
    PD  ∈ [0, 1]        pullback depth: max retracement within current run
    V   ∈ ℝ+            volatility-normalized threshold: brick_size / ATR

Transition law:
    S(t) → S(t+1) requires |ΔP| ≥ brick_size (continuation or reversal threshold)

Continuation function C(S):
    Fires when new brick confirms in direction d (same as current run)
    Effect: n += 1, L += 1, E recalculated, RP reset toward 0, PD updated

Reversal function Rv(S):
    Fires when new brick confirms in direction -d
    Effect: n += 1, d flips, L resets to 1, E recalculated, RP reset, PD resets to 0

Stability conditions:
    A state is STABLE if RP < stability_threshold (default 0.3) and L >= 2
    A state is UNSTABLE (pre-reversal) if RP > 0.7
    A state is TRANSITIONAL if 0.3 <= RP <= 0.7
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional
import numpy as np

from renko_engine.core.renko_transform import RenkoBrick, PendingBrick


class StabilityRegime(Enum):
    STABLE = "stable"               # low reversal pressure, established run
    TRANSITIONAL = "transitional"   # moderate reversal pressure
    UNSTABLE = "unstable"           # high reversal pressure, near flip
    NASCENT = "nascent"             # run just started (L < 2), insufficient data


@dataclass
class RenkoState:
    """
    Concrete state vector S(t).

    All fields are derived deterministically from the brick history
    and the current pending brick — no hidden state, no lookahead.
    """
    direction: int                  # d ∈ {+1, -1}
    brick_index: int                # n
    sequence_length: int            # L
    expansion_rate: float           # E (bricks per unit time)
    reversal_pressure: float        # RP ∈ [0, 1]
    pullback_depth: float           # PD ∈ [0, 1]
    volatility_normalized_threshold: float  # V = brick_size / ATR

    @property
    def regime(self) -> StabilityRegime:
        if self.sequence_length < 2:
            return StabilityRegime.NASCENT
        if self.reversal_pressure > 0.7:
            return StabilityRegime.UNSTABLE
        if self.reversal_pressure < 0.3:
            return StabilityRegime.STABLE
        return StabilityRegime.TRANSITIONAL

    def __repr__(self) -> str:
        d = "+1" if self.direction == 1 else "-1"
        return (f"S(d={d}, n={self.brick_index}, L={self.sequence_length}, "
                f"E={self.expansion_rate:.3f}, RP={self.reversal_pressure:.3f}, "
                f"PD={self.pullback_depth:.3f}, V={self.volatility_normalized_threshold:.3f}, "
                f"regime={self.regime.value})")


class StateTransitionEngine:
    """
    Computes S(t) from brick history + pending brick, and tracks
    the continuation/reversal transition functions.

    Usage:
        engine = StateTransitionEngine(brick_size=0.0025, atr=0.003)
        for brick in confirmed_bricks:
            state = engine.on_new_brick(brick, pending)
    """

    def __init__(self, brick_size: float, atr: float = float('nan')) -> None:
        self.brick_size = brick_size
        self.atr = atr
        self.history: List[RenkoBrick] = []
        self.states: List[RenkoState] = []
        self._run_start_tick: int = 0
        self._run_extremes: List[float] = []  # closes within current run, for PD calc

    # ------------------------------------------------------------------
    # Transition functions
    # ------------------------------------------------------------------

    def on_new_brick(
        self,
        brick: RenkoBrick,
        pending: Optional[PendingBrick] = None,
    ) -> RenkoState:
        """
        Apply continuation or reversal function based on brick direction
        relative to current run, then compute the resulting state S(t).
        """
        is_continuation = (
            self.history
            and brick.direction == self.history[-1].direction
        )

        if is_continuation:
            state = self._continuation(brick, pending)
        else:
            state = self._reversal(brick, pending)

        self.history.append(brick)
        self.states.append(state)
        return state

    def _continuation(
        self,
        brick: RenkoBrick,
        pending: Optional[PendingBrick],
    ) -> RenkoState:
        """
        C(S): same-direction brick confirmed.
        L += 1, E recalculated from tick deltas, RP based on pending proximity,
        PD updated with any retracement seen within the run.
        """
        self._run_extremes.append(brick.close)
        L = brick.sequence_pos

        E = self._expansion_rate(L)
        RP = self._reversal_pressure(brick.direction, pending)
        PD = self._pullback_depth(brick.direction)
        V = self.brick_size / self.atr if (self.atr and self.atr > 0) else float('nan')

        return RenkoState(
            direction=brick.direction,
            brick_index=brick.brick_index,
            sequence_length=L,
            expansion_rate=E,
            reversal_pressure=RP,
            pullback_depth=PD,
            volatility_normalized_threshold=V,
        )

    def _reversal(
        self,
        brick: RenkoBrick,
        pending: Optional[PendingBrick],
    ) -> RenkoState:
        """
        Rv(S): opposite-direction brick confirmed.
        d flips, L resets to 1, run extremes reset, PD resets to 0.
        """
        self._run_start_tick = brick.tick_index
        self._run_extremes = [brick.close]

        E = self._expansion_rate(1)
        RP = self._reversal_pressure(brick.direction, pending)
        V = self.brick_size / self.atr if (self.atr and self.atr > 0) else float('nan')

        return RenkoState(
            direction=brick.direction,
            brick_index=brick.brick_index,
            sequence_length=1,
            expansion_rate=E,
            reversal_pressure=RP,
            pullback_depth=0.0,
            volatility_normalized_threshold=V,
        )

    # ------------------------------------------------------------------
    # Derived metrics
    # ------------------------------------------------------------------

    def _expansion_rate(self, sequence_length: int) -> float:
        """
        E = L / Δticks_since_run_start

        High E = fast brick formation = strong directional momentum.
        Low E  = slow brick formation = weakening momentum / consolidation.
        """
        if not self.history:
            return 0.0
        latest_tick = self.history[-1].tick_index if self.history else 0
        elapsed = max(latest_tick - self._run_start_tick, 1)
        return sequence_length / elapsed

    def _reversal_pressure(
        self,
        direction: int,
        pending: Optional[PendingBrick],
    ) -> float:
        """
        RP ∈ [0, 1]: normalized proximity of current price action to the
        reversal threshold, relative to the full 2b reversal distance.

        RP = 1 - (distance_to_reversal / (2 * brick_size))

        RP → 0: price near continuation threshold, far from reversal (stable)
        RP → 1: price near reversal threshold (unstable, pre-flip)
        """
        if pending is None:
            return 0.0
        dist = pending.distance_to_reversal
        rp = 1.0 - (dist / (2.0 * self.brick_size))
        return float(np.clip(rp, 0.0, 1.0))

    def _pullback_depth(self, direction: int) -> float:
        """
        PD ∈ [0, 1]: maximum retracement within the current directional run,
        normalized by total run displacement.

        PD = max_retracement / total_run_range

        High PD → choppy run with significant give-back (weak trend)
        Low PD  → clean monotonic run (strong trend)
        """
        if len(self._run_extremes) < 2:
            return 0.0

        closes = np.array(self._run_extremes)
        if direction == 1:
            running_max = np.maximum.accumulate(closes)
            retracement = running_max - closes
            total_range = closes[-1] - closes[0]
        else:
            running_min = np.minimum.accumulate(closes)
            retracement = closes - running_min
            total_range = closes[0] - closes[-1]

        if total_range <= 0:
            return 0.0

        max_retracement = float(np.max(retracement))
        return float(np.clip(max_retracement / total_range, 0.0, 1.0))

    # ------------------------------------------------------------------
    # Transition probability model (empirical, optional)
    # ------------------------------------------------------------------

    def empirical_transition_matrix(self) -> dict:
        """
        Computes empirical P(continuation | L, RP_bucket) and
        P(reversal | L, RP_bucket) from observed history.

        This is descriptive, NOT predictive of future regimes — it
        characterizes what HAS happened, useful for backtesting validation
        and for the Adaptation Engine's regime calibration.

        Returns dict keyed by (sequence_length_bucket, rp_bucket) →
            {"continuation_prob": p, "reversal_prob": 1-p, "n_obs": n}
        """
        if len(self.states) < 2:
            return {}

        buckets: dict = {}
        for i in range(len(self.states) - 1):
            s = self.states[i]
            nxt = self.states[i + 1]

            L_bucket = min(s.sequence_length, 10)  # cap at 10+
            rp_bucket = round(s.reversal_pressure, 1)
            key = (L_bucket, rp_bucket)

            is_continuation = nxt.direction == s.direction

            if key not in buckets:
                buckets[key] = {"continuations": 0, "reversals": 0}

            if is_continuation:
                buckets[key]["continuations"] += 1
            else:
                buckets[key]["reversals"] += 1

        result = {}
        for key, counts in buckets.items():
            n = counts["continuations"] + counts["reversals"]
            result[key] = {
                "continuation_prob": counts["continuations"] / n,
                "reversal_prob": counts["reversals"] / n,
                "n_obs": n,
            }
        return result
