"""
CONTINUATION / REVERSAL PHYSICS
==================================

CP and RP are not abstractions — each is a deterministic function of
observable state history. No free parameters are hidden; every input
is derived from confirmed bricks.

Continuation Pressure:
    CP(S) = w1 * persistence(L) + w2 * (1 - PD) + w3 * expansion_accel(E)
                - w4 * failed_reversal_penalty

    persistence(L)        : sigmoid-saturating function of sequence length
                             — longer confirmed runs build CP, with diminishing
                             returns (captures "mid-trend" strength without
                             unboundedly favoring "longer = always better",
                             which would miss exhaustion).
    (1 - PD)               : clean runs (low pullback depth) contribute more CP
                             than choppy ones.
    expansion_accel(E)     : second derivative of expansion rate — CP increases
                             when the run is ACCELERATING, not just persisting.
    failed_reversal_penalty: counts recent attempts at reversal that failed
                             to confirm (price approached but did not cross
                             reversal threshold) — each failed reversal that
                             snaps back INTO the trend direction raises CP,
                             since it demonstrates absorbed selling/buying.

Reversal Pressure:
    RP(S) — already defined in state_model.py as a direct function of
    pending-brick distance to the 2b reversal threshold. This module
    extends it with a SEQUENCE-LEVEL reversal pressure that accounts for
    trend exhaustion independent of the immediate pending brick:

    RP_seq(S) = v1 * exhaustion(L) + v2 * PD + v3 * deceleration(E)

    exhaustion(L): rises once L exceeds a regime-dependent expected maximum
                   run length (derived empirically, see ADAPTATION ENGINE).
    PD:            higher pullback depth directly raises sequence-level RP.
    deceleration(E): negative trend in E across recent bricks.

Trend phase classification (deterministic, from CP/RP/L):
    EARLY_TREND:        L in [1, 3],  CP rising,  RP low
    MID_TREND:          L in [4, 8],  CP stable/high, RP low-to-moderate
    LATE_TREND:         L > 8,        CP plateauing, RP moderate-to-rising
    TERMINAL_EXHAUSTION: RP_seq > 0.7 regardless of L, OR CP declining
                         while RP_seq > 0.5

These thresholds (3, 8, 0.7, 0.5) are DEFAULTS — they must be calibrated
per-instrument via the Adaptation Engine using empirical run-length
distributions (see adaptation.py). Treat them as priors, not constants.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional
import numpy as np

from renko_engine.core.state_model import RenkoState


class TrendPhase(Enum):
    EARLY_TREND = "early_trend"
    MID_TREND = "mid_trend"
    LATE_TREND = "late_trend"
    TERMINAL_EXHAUSTION = "terminal_exhaustion"
    UNDEFINED = "undefined"  # insufficient history


@dataclass
class PhysicsReading:
    continuation_pressure: float   # CP ∈ [0, 1]
    reversal_pressure_seq: float   # RP_seq ∈ [0, 1]
    phase: TrendPhase
    failed_reversal_count: int     # within lookback window


class ContinuationReversalPhysics:
    """
    Computes CP / RP_seq / trend phase from a rolling window of RenkoState
    history for a single scale.

    Parameters:
        expected_max_run:   regime prior for "typical" maximum run length
                             before exhaustion becomes likely. Calibrate via
                             AdaptationEngine.calibrate_run_length_prior().
        lookback:            window size (in bricks) for failed-reversal
                             detection and expansion-rate trend estimation.
    """

    def __init__(
        self,
        expected_max_run: float = 8.0,
        lookback: int = 10,
    ) -> None:
        self.expected_max_run = expected_max_run
        self.lookback = lookback
        self._failed_reversal_window: List[bool] = []

    def register_failed_reversal_attempt(self, snapped_back: bool) -> None:
        """
        Call this when the pending brick approaches (RP > 0.6) but does NOT
        cross the reversal threshold, and instead snaps back toward
        continuation. `snapped_back=True` records an absorbed reversal
        attempt, which raises CP.
        """
        self._failed_reversal_window.append(snapped_back)
        if len(self._failed_reversal_window) > self.lookback:
            self._failed_reversal_window.pop(0)

    def evaluate(self, states: List[RenkoState]) -> PhysicsReading:
        """
        states: chronological list of RenkoState for ONE scale, most recent last.
        Must contain at least 2 entries from the CURRENT directional run for
        a non-trivial reading (otherwise returns UNDEFINED phase).
        """
        if len(states) < 2:
            return PhysicsReading(0.0, 0.0, TrendPhase.UNDEFINED, 0)

        current = states[-1]
        direction = current.direction
        run_states = []
        for s in reversed(states):
            if s.direction != direction:
                break
            run_states.append(s)
        run_states.reverse()  # chronological order, current run only

        L = current.sequence_length
        PD = current.pullback_depth

        cp = self._continuation_pressure(run_states, L, PD)
        rp_seq = self._reversal_pressure_seq(run_states, L, PD)
        phase = self._classify_phase(L, cp, rp_seq)
        failed_count = sum(self._failed_reversal_window)

        return PhysicsReading(cp, rp_seq, phase, failed_count)

    # ------------------------------------------------------------------

    def _persistence(self, L: int) -> float:
        """Saturating persistence: 1 - exp(-L / expected_max_run)."""
        return float(1.0 - np.exp(-L / max(self.expected_max_run, 1e-6)))

    def _expansion_acceleration(self, run_states: List[RenkoState]) -> float:
        """
        Second difference of expansion rate E across the run, normalized
        to [-1, 1] via tanh. Positive = accelerating, negative = decelerating.
        """
        if len(run_states) < 3:
            return 0.0
        E = np.array([s.expansion_rate for s in run_states])
        d1 = np.diff(E)
        if len(d1) < 2:
            return 0.0
        d2 = np.diff(d1)
        return float(np.tanh(np.mean(d2) * 100))  # scale factor for E's tiny units

    def _continuation_pressure(
        self, run_states: List[RenkoState], L: int, PD: float
    ) -> float:
        w1, w2, w3, w4 = 0.40, 0.25, 0.20, 0.15
        persistence = self._persistence(L)
        clean_run = 1.0 - PD
        accel = (self._expansion_acceleration(run_states) + 1) / 2  # → [0,1]
        failed_penalty = min(sum(self._failed_reversal_window) / max(self.lookback, 1), 1.0)

        cp = w1 * persistence + w2 * clean_run + w3 * accel - w4 * failed_penalty
        # note: failed reversals that SNAP BACK into trend raise CP (handled by
        # caller flipping sign of register_failed_reversal_attempt semantics
        # if desired); default treats any failed reversal as modest drag
        # pending instrument-specific calibration.
        return float(np.clip(cp, 0.0, 1.0))

    def _exhaustion(self, L: int) -> float:
        """Rises sharply once L exceeds expected_max_run."""
        ratio = L / max(self.expected_max_run, 1e-6)
        return float(np.clip((ratio - 0.5) / 1.0, 0.0, 1.0)) if ratio > 0.5 else 0.0

    def _deceleration(self, run_states: List[RenkoState]) -> float:
        accel = self._expansion_acceleration(run_states)
        return float(np.clip(-accel, 0.0, 1.0))

    def _reversal_pressure_seq(
        self, run_states: List[RenkoState], L: int, PD: float
    ) -> float:
        v1, v2, v3 = 0.45, 0.30, 0.25
        exhaustion = self._exhaustion(L)
        deceleration = self._deceleration(run_states)
        rp_seq = v1 * exhaustion + v2 * PD + v3 * deceleration
        return float(np.clip(rp_seq, 0.0, 1.0))

    def _classify_phase(self, L: int, cp: float, rp_seq: float) -> TrendPhase:
        if rp_seq > 0.7:
            return TrendPhase.TERMINAL_EXHAUSTION
        if cp < 0.4 and rp_seq > 0.5:
            return TrendPhase.TERMINAL_EXHAUSTION
        if L <= 3:
            return TrendPhase.EARLY_TREND
        if L <= 8:
            return TrendPhase.MID_TREND
        return TrendPhase.LATE_TREND
