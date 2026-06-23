"""
LAYER 4 — ADAPTATION ENGINE
==============================

Adjusts model parameters based on observed regime characteristics.
This is the only layer permitted to mutate parameters used by Layers 1-3
(brick sizes, expected_max_run, bias_threshold). It operates on a
rolling calibration window and NEVER uses future data (no lookahead).

Adaptation targets:

    1. Brick size recalibration (per scale)
       Recompute b_super/b_macro/b_trigger from trailing ATR every
       `recalibration_period` bricks. Ratios (k_s, k_m, k_t) are fixed;
       only the ATR base shifts with volatility regime.

    2. Expected max run length prior
       Recompute from the empirical distribution of completed run
       lengths within the calibration window (used by
       ContinuationReversalPhysics.expected_max_run).
       expected_max_run = percentile(run_lengths, exhaustion_percentile)
       (default 75th percentile — runs longer than this are "long" for
       the current regime).

    3. Information bias threshold
       If realized compression_ratio drifts persistently outside the
       healthy band despite brick resizing (e.g., instrument's volatility
       structure changed character, not just magnitude), widen or
       tighten bias_threshold conservatively — never loosen tolerance
       below 0.3 nor tighten above 0.7 (hard bounds).

Regime classification (drives which calibration profile is active):
    TRENDING:    realized run-length distribution right-skewed, mean run
                 length > 1.5x trigger-scale prior
    CHOPPY:      mean run length <= 1.5, reversal frequency high
    VOLATILE:    ATR expanding > volatility_expansion_threshold over window
    QUIET:       ATR contracting, compression_ratio rising sharply

Each regime maps to a distinct parameter profile (see REGIME_PROFILES).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Tuple
import numpy as np

from renko_engine.core.renko_transform import RenkoTransform


class MarketRegime(Enum):
    TRENDING = "trending"
    CHOPPY = "choppy"
    VOLATILE = "volatile"
    QUIET = "quiet"
    UNDEFINED = "undefined"


@dataclass
class CalibrationResult:
    regime: MarketRegime
    super_brick: float
    macro_brick: float
    trigger_brick: float
    expected_max_run: float
    bias_threshold: float


# Fixed scale ratios — only the ATR base shifts with regime.
SCALE_RATIOS = {"super": 3.0, "macro": 1.5, "trigger": 0.5}

REGIME_ADJUSTMENTS = {
    MarketRegime.TRENDING: {"max_run_mult": 1.2, "bias_threshold": 0.55},
    MarketRegime.CHOPPY:   {"max_run_mult": 0.7, "bias_threshold": 0.40},
    MarketRegime.VOLATILE: {"max_run_mult": 0.9, "bias_threshold": 0.45},
    MarketRegime.QUIET:    {"max_run_mult": 1.0, "bias_threshold": 0.50},
    MarketRegime.UNDEFINED: {"max_run_mult": 1.0, "bias_threshold": 0.50},
}


class AdaptationEngine:
    """
    Periodically recalibrates engine parameters from a trailing window
    of OHLC data. Designed to be invoked every `recalibration_period`
    confirmed trigger-scale bricks (not every tick — recalibrating on
    every tick would inject noise into parameter selection).
    """

    def __init__(
        self,
        recalibration_period: int = 50,
        atr_period: int = 14,
        exhaustion_percentile: float = 75.0,
        volatility_expansion_threshold: float = 1.3,
    ) -> None:
        self.recalibration_period = recalibration_period
        self.atr_period = atr_period
        self.exhaustion_percentile = exhaustion_percentile
        self.volatility_expansion_threshold = volatility_expansion_threshold

        self._atr_history: List[float] = []
        self.calibration_history: List[CalibrationResult] = []

    def calibrate(
        self,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        trigger_transform: RenkoTransform,
    ) -> CalibrationResult:
        """
        Run a full recalibration pass using the trailing window
        [highs, lows, closes] (caller is responsible for windowing —
        this method does not look beyond the arrays it is given).
        """
        atr = RenkoTransform.estimate_brick_size_from_atr(
            highs, lows, closes, period=self.atr_period, multiplier=1.0
        )
        self._atr_history.append(atr)

        regime = self._classify_regime(trigger_transform, atr)
        adjustments = REGIME_ADJUSTMENTS[regime]

        run_lengths = [length for _, length in trigger_transform.get_sequence_runs()]
        if run_lengths:
            base_max_run = float(np.percentile(run_lengths, self.exhaustion_percentile))
        else:
            base_max_run = 8.0  # prior default

        expected_max_run = base_max_run * adjustments["max_run_mult"]
        bias_threshold = float(np.clip(adjustments["bias_threshold"], 0.3, 0.7))

        result = CalibrationResult(
            regime=regime,
            super_brick=atr * SCALE_RATIOS["super"],
            macro_brick=atr * SCALE_RATIOS["macro"],
            trigger_brick=atr * SCALE_RATIOS["trigger"],
            expected_max_run=expected_max_run,
            bias_threshold=bias_threshold,
        )
        self.calibration_history.append(result)
        return result

    def _classify_regime(
        self,
        trigger_transform: RenkoTransform,
        current_atr: float,
    ) -> MarketRegime:
        runs = trigger_transform.get_sequence_runs()
        if not runs:
            return MarketRegime.UNDEFINED

        run_lengths = [length for _, length in runs]
        mean_run = float(np.mean(run_lengths))

        volatility_expanding = False
        if len(self._atr_history) >= 2:
            prior_atr = self._atr_history[-2]
            if prior_atr > 0:
                volatility_expanding = (current_atr / prior_atr) > self.volatility_expansion_threshold

        compression_ratio = trigger_transform.compression_ratio

        if volatility_expanding:
            return MarketRegime.VOLATILE
        if mean_run <= 1.5:
            return MarketRegime.CHOPPY
        if mean_run > 1.5 and not np.isnan(compression_ratio) and compression_ratio > 30:
            return MarketRegime.QUIET
        return MarketRegime.TRENDING

    def should_recalibrate(self, bricks_since_last: int) -> bool:
        return bricks_since_last >= self.recalibration_period
