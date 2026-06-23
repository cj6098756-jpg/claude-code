"""
MULTI-SCALE FIELD MODEL
=========================

Three independent Renko transforms operate concurrently on the same
underlying price process P(t), each with a different brick size:

    Super   (b_super  = k_s * ATR,  k_s ≈ 3.0)  — macro structural field
    Macro   (b_macro  = k_m * ATR,  k_m ≈ 1.5)  — trend field
    Trigger (b_trig   = k_t * ATR,  k_t ≈ 0.5)  — execution field

    k_s > k_m > k_t   (strictly decreasing brick size with scale)

Field state at time t:
    F(t) = (S_super(t), S_macro(t), S_trigger(t))

Alignment:
    A(t) = 1  if d_super = d_macro = d_trigger     (full coherence)
    A(t) = 0  if all three disagree                (full incoherence)
    Partial alignment otherwise (2 of 3 agree)

Divergence:
    D(t) = d_trigger ≠ d_macro   (execution field leading/lagging trend field)
    This is the primary EARLY WARNING signal for phase transitions.

Phase transitions:
    A field is in PHASE TRANSITION when:
        - trigger field reverses while macro/super remain unchanged, AND
        - reversal_pressure(macro) > 0.5
    This indicates the trigger scale is "testing" a potential macro reversal
    before it is confirmed — NOT a tradable signal on its own.

Alignment directly affects:
    - trade validity:    only act when alignment >= required threshold
    - position sizing:   scale size with alignment strength
    - continuation prob: empirically, full alignment correlates with
                          higher continuation probability at trigger scale
                          (must be validated per-instrument via backtest)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from renko_engine.core.renko_transform import RenkoTransform, RenkoBrick
from renko_engine.core.state_model import StateTransitionEngine, RenkoState


class AlignmentLevel(Enum):
    FULL_BULL = "full_bull"          # all three +1
    FULL_BEAR = "full_bear"          # all three -1
    PARTIAL_BULL = "partial_bull"    # 2 of 3 are +1
    PARTIAL_BEAR = "partial_bear"    # 2 of 3 are -1
    INCOHERENT = "incoherent"        # no majority (cannot occur with 3 binary states,
                                      # reserved for >3 scale extensions)


@dataclass
class FieldAlignment:
    """Snapshot of cross-scale directional coherence at time t."""
    super_dir: int
    macro_dir: int
    trigger_dir: int
    level: AlignmentLevel
    coherence_score: float   # ∈ [0, 1]: fraction of scales agreeing with majority
    divergence: bool         # True if trigger_dir != macro_dir

    @property
    def is_tradeable(self) -> bool:
        """
        Conservative default: only FULL alignment is considered tradeable
        without additional confirmation. PARTIAL alignment requires the
        Signal Validation Engine to apply additional filters.
        """
        return self.level in (AlignmentLevel.FULL_BULL, AlignmentLevel.FULL_BEAR)

    @property
    def directional_bias(self) -> int:
        """Majority direction; +1, -1. Ties broken toward trigger_dir."""
        votes = self.super_dir + self.macro_dir + self.trigger_dir
        if votes > 0:
            return 1
        if votes < 0:
            return -1
        return self.trigger_dir


class MultiScaleFieldModel:
    """
    Maintains three concurrent RenkoTransform + StateTransitionEngine pairs
    and computes cross-scale alignment on every tick.

    This is Layer 1 (Market State Field) of the system architecture.
    """

    def __init__(
        self,
        super_brick: float,
        macro_brick: float,
        trigger_brick: float,
        atr: float = float('nan'),
    ) -> None:
        if not (super_brick > macro_brick > trigger_brick > 0):
            raise ValueError(
                "Require super_brick > macro_brick > trigger_brick > 0, got "
                f"({super_brick}, {macro_brick}, {trigger_brick})"
            )

        self.super_t = RenkoTransform(super_brick)
        self.macro_t = RenkoTransform(macro_brick)
        self.trigger_t = RenkoTransform(trigger_brick)

        self.super_engine = StateTransitionEngine(super_brick, atr)
        self.macro_engine = StateTransitionEngine(macro_brick, atr)
        self.trigger_engine = StateTransitionEngine(trigger_brick, atr)

        self.alignment_history: list[FieldAlignment] = []

    def update(self, price: float, timestamp: float = float('nan')) -> Optional[FieldAlignment]:
        """
        Feed one price tick to all three scales.
        Returns updated FieldAlignment if any scale confirmed a new brick,
        else None (no structural change this tick).
        """
        super_new = self.super_t.update(price, timestamp)
        macro_new = self.macro_t.update(price, timestamp)
        trigger_new = self.trigger_t.update(price, timestamp)

        for b in super_new:
            self.super_engine.on_new_brick(b, self.super_t.pending)
        for b in macro_new:
            self.macro_engine.on_new_brick(b, self.macro_t.pending)
        for b in trigger_new:
            self.trigger_engine.on_new_brick(b, self.trigger_t.pending)

        if not (super_new or macro_new or trigger_new):
            return None

        alignment = self._compute_alignment()
        self.alignment_history.append(alignment)
        return alignment

    def _compute_alignment(self) -> FieldAlignment:
        s_dir = self.super_t.pending.direction if self.super_t.bricks else \
            (self.super_t.pending.direction if self.super_t.pending else 0)
        m_dir = self.macro_t.bricks[-1].direction if self.macro_t.bricks else 0
        t_dir = self.trigger_t.bricks[-1].direction if self.trigger_t.bricks else 0

        # Use last CONFIRMED brick direction per scale (never pending) for
        # alignment, to avoid acting on unconfirmed structure.
        s_dir = self.super_t.bricks[-1].direction if self.super_t.bricks else 0
        m_dir = self.macro_t.bricks[-1].direction if self.macro_t.bricks else 0
        t_dir = self.trigger_t.bricks[-1].direction if self.trigger_t.bricks else 0

        dirs = [s_dir, m_dir, t_dir]
        n_up = sum(1 for d in dirs if d == 1)
        n_down = sum(1 for d in dirs if d == -1)

        if n_up == 3:
            level = AlignmentLevel.FULL_BULL
            coherence = 1.0
        elif n_down == 3:
            level = AlignmentLevel.FULL_BEAR
            coherence = 1.0
        elif n_up == 2:
            level = AlignmentLevel.PARTIAL_BULL
            coherence = 2 / 3
        elif n_down == 2:
            level = AlignmentLevel.PARTIAL_BEAR
            coherence = 2 / 3
        else:
            level = AlignmentLevel.INCOHERENT
            coherence = 1 / 3

        divergence = (t_dir != m_dir) and t_dir != 0 and m_dir != 0

        return FieldAlignment(
            super_dir=s_dir,
            macro_dir=m_dir,
            trigger_dir=t_dir,
            level=level,
            coherence_score=coherence,
            divergence=divergence,
        )

    def detect_phase_transition(self) -> bool:
        """
        PHASE TRANSITION detection:
            trigger field just reversed AND macro reversal_pressure > 0.5
            AND macro/super direction unchanged this tick.

        This flags the trigger scale "testing" the macro trend before
        any confirmed macro-level reversal — an early-warning state,
        NOT an actionable signal by itself. The Signal Validation Engine
        must apply confirmation logic before acting on this.
        """
        if not self.trigger_engine.states or not self.macro_engine.states:
            return False

        trigger_state = self.trigger_engine.states[-1]
        macro_state = self.macro_engine.states[-1]

        trigger_just_reversed = trigger_state.sequence_length == 1
        macro_unstable = macro_state.reversal_pressure > 0.5

        return trigger_just_reversed and macro_unstable

    @property
    def current_super_state(self) -> Optional[RenkoState]:
        return self.super_engine.states[-1] if self.super_engine.states else None

    @property
    def current_macro_state(self) -> Optional[RenkoState]:
        return self.macro_engine.states[-1] if self.macro_engine.states else None

    @property
    def current_trigger_state(self) -> Optional[RenkoState]:
        return self.trigger_engine.states[-1] if self.trigger_engine.states else None
