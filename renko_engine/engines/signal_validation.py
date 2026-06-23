"""
LAYER 2 — SIGNAL VALIDATION ENGINE
=====================================

Determines whether the current Market State Field (Layer 1) constitutes
an ACTIONABLE structure, by composing:

    1. Field alignment   (MultiScaleFieldModel.FieldAlignment)
    2. Physics reading   (ContinuationReversalPhysics.PhysicsReading) per scale
    3. Information bias  (InformationTheoryAnalyzer.InformationProfile) per scale

A signal is REJECTED (ambiguity enforced, per JUDGE role) unless ALL of:

    R1. Field alignment.is_tradeable == True (FULL_BULL or FULL_BEAR)
        — partial alignment is explicitly insufficient by default.
    R2. Trigger-scale phase ∈ {EARLY_TREND, MID_TREND}
        — LATE_TREND and TERMINAL_EXHAUSTION reject new entries
          (they are exit/avoid signals, not entry signals).
    R3. Macro-scale information bias < bias_threshold (default 0.5)
        — if the macro Renko transform is too distorted, do not trust it.
    R4. No active phase_transition warning on the trigger scale pointing
        AGAINST the proposed trade direction.
    R5. continuation_pressure(trigger) > reversal_pressure_seq(trigger)
        — the immediate scale must favor continuation over reversal.

If all five hold, the engine emits a ValidatedSignal with a confidence
score; otherwise it emits None and records the specific rejection reason
(for audit / backtesting diagnostics).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List
import numpy as np

from renko_engine.core.field_model import FieldAlignment, MultiScaleFieldModel
from renko_engine.physics.continuation_reversal import (
    ContinuationReversalPhysics,
    PhysicsReading,
    TrendPhase,
)
from renko_engine.physics.information_theory import (
    InformationTheoryAnalyzer,
    InformationProfile,
)


@dataclass
class ValidatedSignal:
    direction: int                   # +1 (long) / -1 (short)
    confidence: float                 # ∈ [0, 1]
    alignment: FieldAlignment
    trigger_physics: PhysicsReading
    macro_info_profile: InformationProfile
    rejection_reason: Optional[str] = None

    @property
    def is_valid(self) -> bool:
        return self.rejection_reason is None


class SignalValidationEngine:
    """
    JUDGE role: enforces the five rejection criteria (R1-R5) strictly.
    No partial credit — any single failed criterion rejects the signal.
    """

    def __init__(
        self,
        bias_threshold: float = 0.5,
        min_confidence: float = 0.55,
    ) -> None:
        self.bias_threshold = bias_threshold
        self.min_confidence = min_confidence

    def validate(
        self,
        field_model: MultiScaleFieldModel,
        trigger_physics_engine: ContinuationReversalPhysics,
        macro_info_analyzer: InformationTheoryAnalyzer,
    ) -> Optional[ValidatedSignal]:
        alignment = field_model._compute_alignment()

        # R1: full alignment required
        if not alignment.is_tradeable:
            return self._reject(alignment, "R1: alignment not full (partial/incoherent)")

        direction = alignment.directional_bias

        trigger_states = field_model.trigger_engine.states
        if len(trigger_states) < 2:
            return self._reject(alignment, "R2: insufficient trigger-scale history")

        trigger_physics = trigger_physics_engine.evaluate(trigger_states)

        # R2: phase must be early or mid trend
        if trigger_physics.phase not in (TrendPhase.EARLY_TREND, TrendPhase.MID_TREND):
            return self._reject(
                alignment, f"R2: trigger phase={trigger_physics.phase.value} (not entry-eligible)",
                trigger_physics=trigger_physics,
            )

        # R3: macro information bias
        macro_profile = macro_info_analyzer.analyze(field_model.macro_t)
        if macro_profile.signal_bias_score >= self.bias_threshold:
            return self._reject(
                alignment,
                f"R3: macro signal_bias={macro_profile.signal_bias_score:.2f} >= {self.bias_threshold}",
                trigger_physics=trigger_physics,
                macro_profile=macro_profile,
            )

        # R4: phase transition warning against proposed direction
        if field_model.detect_phase_transition():
            macro_state = field_model.current_macro_state
            if macro_state and macro_state.direction != direction:
                return self._reject(
                    alignment,
                    "R4: active phase-transition warning against proposed direction",
                    trigger_physics=trigger_physics,
                    macro_profile=macro_profile,
                )

        # R5: continuation pressure must dominate
        if trigger_physics.continuation_pressure <= trigger_physics.reversal_pressure_seq:
            return self._reject(
                alignment,
                f"R5: CP({trigger_physics.continuation_pressure:.2f}) <= "
                f"RP_seq({trigger_physics.reversal_pressure_seq:.2f})",
                trigger_physics=trigger_physics,
                macro_profile=macro_profile,
            )

        confidence = self._compute_confidence(alignment, trigger_physics, macro_profile)
        if confidence < self.min_confidence:
            return self._reject(
                alignment,
                f"confidence {confidence:.2f} < min_confidence {self.min_confidence}",
                trigger_physics=trigger_physics,
                macro_profile=macro_profile,
            )

        return ValidatedSignal(
            direction=direction,
            confidence=confidence,
            alignment=alignment,
            trigger_physics=trigger_physics,
            macro_info_profile=macro_profile,
        )

    def _reject(
        self,
        alignment: FieldAlignment,
        reason: str,
        trigger_physics: Optional[PhysicsReading] = None,
        macro_profile: Optional[InformationProfile] = None,
    ) -> ValidatedSignal:
        return ValidatedSignal(
            direction=alignment.directional_bias,
            confidence=0.0,
            alignment=alignment,
            trigger_physics=trigger_physics or PhysicsReading(0, 0, TrendPhase.UNDEFINED, 0),
            macro_info_profile=macro_profile or InformationProfile(
                float('nan'), float('nan'), float('nan'), 1.0, (5.0, 50.0)
            ),
            rejection_reason=reason,
        )

    def _compute_confidence(
        self,
        alignment: FieldAlignment,
        trigger_physics: PhysicsReading,
        macro_profile: InformationProfile,
    ) -> float:
        """
        Weighted blend of coherence, continuation dominance, and
        information reliability. No single factor can push confidence
        to 1.0 — caps total at 0.95 to reflect irreducible Renko
        compression uncertainty.
        """
        coherence_term = alignment.coherence_score                       # ∈ [2/3, 1]
        cp_dominance = trigger_physics.continuation_pressure - trigger_physics.reversal_pressure_seq
        cp_term = float(np.clip((cp_dominance + 1) / 2, 0.0, 1.0))       # ∈ [0, 1]
        reliability_term = 1.0 - macro_profile.signal_bias_score          # ∈ [0, 1]

        confidence = 0.35 * coherence_term + 0.40 * cp_term + 0.25 * reliability_term
        return float(np.clip(confidence, 0.0, 0.95))
