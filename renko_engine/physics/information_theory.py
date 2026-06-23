"""
INFORMATION THEORY LAYER
==========================

Renko is fundamentally a LOSSY COMPRESSION OPERATOR on the price process.
This module quantifies what is removed, preserved, and distorted, and
produces a SIGNAL BIAS SCORE used to discount confidence in Renko-derived
signals when compression is severe.

Removed information:
    - Absolute time: brick k carries no duration information directly
      (tick_index/timestamp are retained for analysis but discarded by
      the transform's core decision logic).
    - Intrabar volatility: a brick that formed via a single sharp move
      is indistinguishable from one that formed via a slow grind,
      UNLESS we look at ticks_per_brick (compression_ratio).
    - Volume fidelity: Renko has no native volume axis; volume must be
      attributed post-hoc to bricks using tick_index ranges, which is
      an approximation (volume within [tick_{k-1}, tick_k) is assigned
      to brick k).

Preserved information:
    - Directional sign of net movement (d_k)
    - Threshold-crossing structure (exact brick boundaries)

Distorted information:
    - Event sequencing: multiple sub-threshold reversals within a single
      brick's tick range are invisible — only the NET displacement matters.
    - Event timing: a brick confirmed by one large tick looks identical,
      structurally, to one confirmed by 500 small ticks.
    - Volume distribution: volume is collapsed to brick-level aggregates,
      losing intrabar concentration (e.g., volume spike at the very end).

SIGNAL BIAS SCORE:
    B ∈ [0, 1], higher = more distorted / less trustworthy as a standalone
    signal source.

    B = α * compression_excess + β * volatility_clustering_loss
            + γ * sequencing_uncertainty

    compression_excess:       how far compression_ratio exceeds a "healthy"
                              band (5-50 ticks/brick); both too-low (noise)
                              and too-high (over-smoothing) raise B.
    volatility_clustering_loss: variance of ticks_per_brick — high variance
                              means brick formation speed is inconsistent,
                              implying regime-mixing within the sample.
    sequencing_uncertainty:   fraction of bricks formed by a SINGLE tick
                              crossing >1 brick threshold (gap bricks) —
                              these bricks have NO intrabar structure at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List
import numpy as np

from renko_engine.core.renko_transform import RenkoTransform


@dataclass
class InformationProfile:
    compression_ratio: float          # mean ticks per brick
    compression_variance: float       # variance of ticks per brick
    gap_brick_fraction: float         # fraction of bricks from multi-threshold ticks
    signal_bias_score: float          # B ∈ [0, 1]
    healthy_band: tuple                # (low, high) compression ratio considered healthy

    @property
    def is_reliable(self) -> bool:
        return self.signal_bias_score < 0.4


class InformationTheoryAnalyzer:
    """
    Wraps a RenkoTransform instance to produce an InformationProfile.

    Use this BEFORE trusting signals from a given brick_size/instrument
    combination — high bias score means the transform parameters need
    recalibration (see AdaptationEngine).
    """

    def __init__(
        self,
        healthy_band: tuple = (5.0, 50.0),
        alpha: float = 0.5,
        beta: float = 0.3,
        gamma: float = 0.2,
    ) -> None:
        self.healthy_band = healthy_band
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def analyze(self, transform: RenkoTransform) -> InformationProfile:
        ticks_per_brick = transform._ticks_per_brick  # internal but read-only use
        if not ticks_per_brick:
            return InformationProfile(
                compression_ratio=float('nan'),
                compression_variance=float('nan'),
                gap_brick_fraction=float('nan'),
                signal_bias_score=1.0,
                healthy_band=self.healthy_band,
            )

        cr = float(np.mean(ticks_per_brick))
        cv = float(np.var(ticks_per_brick))

        # Gap bricks: those confirmed at the SAME tick_index as the prior
        # brick (i.e., one tick crossed multiple thresholds).
        bricks = transform.bricks
        gap_count = sum(
            1 for i in range(1, len(bricks))
            if bricks[i].tick_index == bricks[i - 1].tick_index
        )
        gap_fraction = gap_count / max(len(bricks), 1)

        compression_excess = self._compression_excess(cr)
        clustering_loss = self._normalize_variance(cv, cr)

        bias = (
            self.alpha * compression_excess
            + self.beta * clustering_loss
            + self.gamma * gap_fraction
        )
        bias = float(np.clip(bias, 0.0, 1.0))

        return InformationProfile(
            compression_ratio=cr,
            compression_variance=cv,
            gap_brick_fraction=gap_fraction,
            signal_bias_score=bias,
            healthy_band=self.healthy_band,
        )

    def _compression_excess(self, cr: float) -> float:
        low, high = self.healthy_band
        if low <= cr <= high:
            return 0.0
        if cr < low:
            return float(np.clip((low - cr) / low, 0.0, 1.0))
        return float(np.clip((cr - high) / high, 0.0, 1.0))

    def _normalize_variance(self, variance: float, mean: float) -> float:
        """Coefficient of variation, capped at 1.0 for stability."""
        if mean <= 0:
            return 1.0
        cv_normalized = np.sqrt(variance) / mean
        return float(np.clip(cv_normalized, 0.0, 1.0))

    @staticmethod
    def attribute_volume_to_bricks(
        transform: RenkoTransform,
        volume_series: np.ndarray,
    ) -> List[float]:
        """
        Post-hoc volume attribution: volume between tick_{k-1} and tick_k
        (exclusive-inclusive) is summed and attributed to brick k.

        This is an APPROXIMATION — true intrabar volume distribution within
        the brick is lost. Returns one aggregate volume value per brick.
        """
        bricks = transform.bricks
        if not bricks:
            return []

        volumes = []
        prev_tick = 0
        for brick in bricks:
            tick_range = volume_series[prev_tick:brick.tick_index + 1]
            volumes.append(float(np.sum(tick_range)))
            prev_tick = brick.tick_index + 1
        return volumes
