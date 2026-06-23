"""
RENKO STATE-FIELD ENGINE — CODEX LEVEL 3
=========================================

A state-based market model using Renko as a nonlinear transformation layer.

Renko is NOT price.
Renko is: T(P) — a threshold-based, time-removed, event-driven transformation.

Architecture:
    Layer 1: Market State Field       — structural condition from Renko state transitions
    Layer 2: Signal Validation Engine — determines if structure is actionable
    Layer 3: Execution Engine         — converts structure → trade instructions
    Layer 4: Adaptation Engine        — adjusts parameters based on regime

Mathematical foundation:
    Given price process P(t) and brick size b:
        R = T(P, b)  where T removes time, preserves directional threshold crossings

    State vector S(t) ∈ ℝ^7:
        S = (direction, brick_index, sequence_length, expansion_rate,
             reversal_pressure, pullback_depth, volatility_normalized_threshold)
"""

from renko_engine.core.renko_transform import RenkoTransform
from renko_engine.core.state_model import RenkoState, StateTransitionEngine
from renko_engine.core.field_model import MultiScaleFieldModel, FieldAlignment

__version__ = "1.0.0"
__all__ = [
    "RenkoTransform",
    "RenkoState",
    "StateTransitionEngine",
    "MultiScaleFieldModel",
    "FieldAlignment",
]
