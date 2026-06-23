"""
LAYER 3 — EXECUTION ENGINE
=============================

Converts a ValidatedSignal + ongoing field state into concrete,
state-dependent trade instructions.

Position lifecycle (state machine):

    FLAT --entry_signal--> OPEN --add_signal--> OPEN (scaled)
    OPEN --stop_hit--> FLAT
    OPEN --exit_signal--> FLAT
    OPEN --invalidation--> FLAT (forced, overrides all other logic)

ENTRY LOGIC:
    Trigger: ValidatedSignal.is_valid == True AND position is FLAT.
    Size:    base_size * confidence * alignment.coherence_score
    Price:   confirmed trigger-brick close (NEVER the pending/unconfirmed
             brick — this enforces delayed confirmation per brick close).

ADD LOGIC (pyramiding):
    Trigger: position OPEN, same direction, AND:
             - trigger_physics.phase == MID_TREND (not early, not late)
             - trigger_physics.continuation_pressure > add_cp_threshold (0.65)
             - current unrealized R-multiple > min_add_r (0.5)
             — i.e., only add to WINNING, MID-TREND, HIGH-CP positions.
    Size:    add_size = base_size * add_fraction * confidence
             (add_fraction default 0.5 — adds are smaller than initial entry)
    Cap:     max_adds per position (default 2) to bound pyramiding risk.

STOP LOGIC:
    Initial stop: placed at the OPEN of the brick that triggered entry,
                   minus (for long) / plus (for short) one brick_size at
                   the TRIGGER scale. This is the structural invalidation
                   level — price returning through the entry brick's open
                   means the entry structure failed.
    Trailing stop: once L (trigger scale) >= trail_activation_run (default 3),
                   stop trails to (close of brick[n-1]) i.e., one brick
                   behind the current confirmed brick. This locks in
                   profit as the run extends, consistent with Renko's
                   discrete structure (stop only moves on brick confirmation,
                   never intrabar).

EXIT LOGIC:
    - reversal_pressure_seq(trigger) > exit_rp_threshold (0.75): exit on
      elevated sequence-level reversal pressure even without a confirmed
      reversal brick (preemptive risk reduction).
    - trend_phase == TERMINAL_EXHAUSTION: full exit, no new entries until
      a fresh reversal+continuation cycle establishes a new early trend.
    - field_model alignment flips to opposing FULL_* level: full exit
      (field has structurally reversed against the position).

INVALIDATION LOGIC (hard override):
    - macro-scale reversal brick confirms AGAINST position direction:
      immediate forced exit regardless of trigger-scale state. This is
      the macro structure overriding the execution-scale read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List

from renko_engine.core.field_model import MultiScaleFieldModel, AlignmentLevel
from renko_engine.engines.signal_validation import ValidatedSignal
from renko_engine.physics.continuation_reversal import TrendPhase, PhysicsReading


class PositionStatus(Enum):
    FLAT = "flat"
    OPEN = "open"


@dataclass
class Position:
    status: PositionStatus = PositionStatus.FLAT
    direction: int = 0
    entry_price: float = 0.0
    entry_brick_open: float = 0.0
    size: float = 0.0
    stop_price: float = 0.0
    n_adds: int = 0
    add_prices: List[float] = field(default_factory=list)
    trigger_brick_size: float = 0.0

    def unrealized_r_multiple(self, current_price: float, initial_risk: float) -> float:
        if initial_risk <= 0:
            return 0.0
        pnl = (current_price - self.entry_price) * self.direction
        return pnl / initial_risk


@dataclass
class ExecutionInstruction:
    action: str             # "enter" | "add" | "exit" | "hold"
    direction: int
    size: float
    price: float
    reason: str


class ExecutionEngine:
    """
    EXECUTIONER role: converts validated structure into deterministic,
    state-dependent trade instructions. Holds no market opinion of its
    own — every decision traces to a specific rule above.
    """

    def __init__(
        self,
        base_size: float = 1.0,
        add_fraction: float = 0.5,
        max_adds: int = 2,
        add_cp_threshold: float = 0.65,
        min_add_r: float = 0.5,
        trail_activation_run: int = 3,
        exit_rp_threshold: float = 0.75,
    ) -> None:
        self.base_size = base_size
        self.add_fraction = add_fraction
        self.max_adds = max_adds
        self.add_cp_threshold = add_cp_threshold
        self.min_add_r = min_add_r
        self.trail_activation_run = trail_activation_run
        self.exit_rp_threshold = exit_rp_threshold

        self.position = Position()

    def on_validated_signal(
        self,
        signal: Optional[ValidatedSignal],
        field_model: MultiScaleFieldModel,
        current_price: float,
    ) -> ExecutionInstruction:
        """
        Single decision point per tick/brick update. Priority order:
            1. Invalidation (hard override)
            2. Exit logic
            3. Add logic (if open)
            4. Entry logic (if flat)
            5. Hold
        """
        invalidation = self._check_invalidation(field_model)
        if invalidation is not None:
            return invalidation

        exit_instr = self._check_exit(field_model, current_price)
        if exit_instr is not None:
            return exit_instr

        if self.position.status == PositionStatus.OPEN:
            add_instr = self._check_add(signal, field_model, current_price)
            if add_instr is not None:
                return add_instr
            return ExecutionInstruction("hold", self.position.direction, 0.0, current_price, "no add/exit condition met")

        # FLAT: check entry
        if signal is not None and signal.is_valid:
            return self._enter(signal, field_model, current_price)

        return ExecutionInstruction("hold", 0, 0.0, current_price, "flat, no valid signal")

    # ------------------------------------------------------------------

    def _enter(
        self,
        signal: ValidatedSignal,
        field_model: MultiScaleFieldModel,
        current_price: float,
    ) -> ExecutionInstruction:
        trigger_bricks = field_model.trigger_t.bricks
        if not trigger_bricks:
            return ExecutionInstruction("hold", 0, 0.0, current_price, "no confirmed trigger brick yet")

        entry_brick = trigger_bricks[-1]
        size = self.base_size * signal.confidence * signal.alignment.coherence_score
        brick_size = field_model.trigger_t.brick_size

        self.position = Position(
            status=PositionStatus.OPEN,
            direction=signal.direction,
            entry_price=entry_brick.close,
            entry_brick_open=entry_brick.open,
            size=size,
            stop_price=entry_brick.open - signal.direction * brick_size,
            n_adds=0,
            add_prices=[],
            trigger_brick_size=brick_size,
        )

        return ExecutionInstruction(
            "enter", signal.direction, size, entry_brick.close,
            f"entry: confidence={signal.confidence:.2f}, alignment={signal.alignment.level.value}",
        )

    def _check_add(
        self,
        signal: Optional[ValidatedSignal],
        field_model: MultiScaleFieldModel,
        current_price: float,
    ) -> Optional[ExecutionInstruction]:
        if signal is None or not signal.is_valid:
            return None
        if signal.direction != self.position.direction:
            return None
        if self.position.n_adds >= self.max_adds:
            return None
        if signal.trigger_physics.phase != TrendPhase.MID_TREND:
            return None
        if signal.trigger_physics.continuation_pressure <= self.add_cp_threshold:
            return None

        initial_risk = abs(self.position.entry_price - self.position.stop_price)
        r_multiple = self.position.unrealized_r_multiple(current_price, initial_risk)
        if r_multiple < self.min_add_r:
            return None

        add_size = self.base_size * self.add_fraction * signal.confidence
        self.position.n_adds += 1
        self.position.add_prices.append(current_price)
        self.position.size += add_size

        return ExecutionInstruction(
            "add", self.position.direction, add_size, current_price,
            f"add #{self.position.n_adds}: CP={signal.trigger_physics.continuation_pressure:.2f}, R={r_multiple:.2f}",
        )

    def _check_exit(
        self,
        field_model: MultiScaleFieldModel,
        current_price: float,
    ) -> Optional[ExecutionInstruction]:
        if self.position.status == PositionStatus.FLAT:
            return None

        trigger_state = field_model.current_trigger_state
        if trigger_state is None:
            return None

        # Trailing stop update (only on brick confirmation, never intrabar)
        if trigger_state.sequence_length >= self.trail_activation_run:
            bricks = field_model.trigger_t.bricks
            if len(bricks) >= 2:
                trail_level = bricks[-2].close
                if self.position.direction == 1:
                    self.position.stop_price = max(self.position.stop_price, trail_level)
                else:
                    self.position.stop_price = min(self.position.stop_price, trail_level)

        # Stop hit
        stop_hit = (
            (self.position.direction == 1 and current_price <= self.position.stop_price)
            or (self.position.direction == -1 and current_price >= self.position.stop_price)
        )
        if stop_hit:
            return self._close("stop hit", current_price)

        # Elevated sequence reversal pressure (uses trigger physics if caller tracks it
        # separately; approximate here via state's own reversal_pressure as proxy)
        if trigger_state.reversal_pressure > self.exit_rp_threshold and \
           trigger_state.direction == self.position.direction:
            return self._close(
                f"elevated reversal pressure {trigger_state.reversal_pressure:.2f}", current_price
            )

        # Field alignment flip against position
        alignment = field_model._compute_alignment()
        opposing_full = (
            (self.position.direction == 1 and alignment.level == AlignmentLevel.FULL_BEAR)
            or (self.position.direction == -1 and alignment.level == AlignmentLevel.FULL_BULL)
        )
        if opposing_full:
            return self._close("field alignment reversed against position", current_price)

        return None

    def _check_invalidation(
        self,
        field_model: MultiScaleFieldModel,
    ) -> Optional[ExecutionInstruction]:
        if self.position.status == PositionStatus.FLAT:
            return None

        macro_state = field_model.current_macro_state
        if macro_state is None:
            return None

        macro_just_reversed = macro_state.sequence_length == 1
        macro_against_position = macro_state.direction != self.position.direction

        if macro_just_reversed and macro_against_position:
            macro_close = field_model.macro_t.bricks[-1].close
            return self._close("macro-scale reversal — hard invalidation", macro_close)

        return None

    def _close(self, reason: str, price: float) -> ExecutionInstruction:
        direction = self.position.direction
        size = self.position.size
        self.position = Position()
        return ExecutionInstruction("exit", direction, size, price, reason)
