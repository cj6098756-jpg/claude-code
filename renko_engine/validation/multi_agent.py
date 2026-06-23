"""
MULTI-AGENT VALIDATION
=========================

Three internal roles enforce rigor before any concept is treated as
part of the live model:

    JUDGE        — enforces formal definitions; rejects ambiguous or
                   untestable concepts at admission time.
    JURY         — compares competing models/parameter sets; evaluates
                   robustness across the sensitivity sweep.
    EXECUTIONER  — converts a validated concept into code-ready trigger
                   specifications (the contract consumed by ExecutionEngine).

These are not separate AI agents — they are deterministic admission/
comparison/compilation functions that gate what may enter the live
pipeline (Layers 1-4). This keeps the model auditable: every active
parameter or rule traces to a passed JUDGE check and, where claimed to
be predictive, a passed JURY robustness check.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Any
import numpy as np

from renko_engine.backtest.framework import Hypothesis, BacktestReport


@dataclass
class JudgeVerdict:
    admitted: bool
    reasons: List[str]


class Judge:
    """
    Enforces formal definitions on any candidate concept before it may
    be wired into the live pipeline. A concept is REJECTED if it fails
    ANY of:

        D1. Has a precise mathematical definition (not prose-only).
        D2. Has at least one measurable variable.
        D3. Has an explicit falsification criterion.
        D4. Does not rely on future/unconfirmed (pending-brick) data.
    """

    def review_hypothesis(self, hypothesis: Hypothesis, uses_pending_brick: bool = False) -> JudgeVerdict:
        reasons = []

        if not hypothesis.statement or len(hypothesis.statement.strip()) < 10:
            reasons.append("D1 failed: statement insufficiently precise")
        if not hypothesis.measurable_variable:
            reasons.append("D2 failed: no measurable variable declared")
        if not hypothesis.falsification_criterion:
            reasons.append("D3 failed: no falsification criterion declared")
        if uses_pending_brick:
            reasons.append("D4 failed: concept relies on unconfirmed pending-brick data (lookahead/repaint risk)")

        return JudgeVerdict(admitted=(len(reasons) == 0), reasons=reasons)


@dataclass
class JuryVerdict:
    robust: bool
    mean_expectancy: float
    expectancy_std: float
    sign_consistency: float   # fraction of sweep runs with same expectancy sign as mean
    notes: List[str]


class Jury:
    """
    Evaluates robustness of a finding across a parameter sensitivity
    sweep (List[BacktestReport] from run_sensitivity_sweep). A finding
    is NOT considered robust unless:

        J1. sign_consistency >= 0.8 (expectancy sign agrees across
            at least 80% of sweep runs)
        J2. expectancy_std / |mean_expectancy| <= 1.0 (coefficient of
            variation bounded — wildly unstable expectancy across
            nearby brick sizes implies overfit to a specific parameter)
        J3. min(total_trades across sweep) >= min_trades_threshold
            (insufficient sample size invalidates any statistic)
    """

    def __init__(self, min_trades_threshold: int = 20) -> None:
        self.min_trades_threshold = min_trades_threshold

    def compare(self, sweep_reports: List[BacktestReport]) -> JuryVerdict:
        if not sweep_reports:
            return JuryVerdict(False, 0.0, 0.0, 0.0, ["no reports provided"])

        expectancies = np.array([r.expectancy_r for r in sweep_reports])
        trade_counts = [r.total_trades for r in sweep_reports]

        mean_exp = float(np.mean(expectancies))
        std_exp = float(np.std(expectancies))

        if mean_exp != 0:
            same_sign = np.sign(expectancies) == np.sign(mean_exp)
            sign_consistency = float(np.mean(same_sign))
        else:
            sign_consistency = 0.0

        notes = []
        robust = True

        if sign_consistency < 0.8:
            robust = False
            notes.append(f"J1 failed: sign_consistency={sign_consistency:.2f} < 0.8")

        cv = std_exp / abs(mean_exp) if mean_exp != 0 else float('inf')
        if cv > 1.0:
            robust = False
            notes.append(f"J2 failed: coefficient_of_variation={cv:.2f} > 1.0")

        if min(trade_counts) < self.min_trades_threshold:
            robust = False
            notes.append(
                f"J3 failed: min_trades={min(trade_counts)} < {self.min_trades_threshold}"
            )

        if robust:
            notes.append("All robustness criteria (J1-J3) passed")

        return JuryVerdict(
            robust=robust,
            mean_expectancy=mean_exp,
            expectancy_std=std_exp,
            sign_consistency=sign_consistency,
            notes=notes,
        )


@dataclass
class TriggerSpec:
    """
    Code-ready, parameterized trigger definition — the contract that
    ExecutionEngine consumes. Produced only for concepts that passed
    both Judge admission and Jury robustness review.
    """
    name: str
    entry_condition: str          # human-readable but precise rule text
    add_condition: str
    stop_condition: str
    exit_condition: str
    invalidation_condition: str
    parameters: Dict[str, Any]


class Executioner:
    """
    Compiles a validated, robust concept into a TriggerSpec. Refuses to
    compile anything that has not passed both gates — this is the final
    checkpoint before a rule becomes part of the live ExecutionEngine
    configuration.
    """

    def compile(
        self,
        name: str,
        judge_verdict: JudgeVerdict,
        jury_verdict: JuryVerdict,
        parameters: Dict[str, Any],
    ) -> TriggerSpec:
        if not judge_verdict.admitted:
            raise ValueError(f"Cannot compile '{name}': Judge rejected — {judge_verdict.reasons}")
        if not jury_verdict.robust:
            raise ValueError(f"Cannot compile '{name}': Jury found not robust — {jury_verdict.notes}")

        return TriggerSpec(
            name=name,
            entry_condition=(
                "FieldAlignment.is_tradeable AND "
                "trigger_phase in {EARLY_TREND, MID_TREND} AND "
                "macro_signal_bias < bias_threshold AND "
                "CP(trigger) > RP_seq(trigger)"
            ),
            add_condition=(
                "position OPEN AND same direction AND "
                "trigger_phase == MID_TREND AND "
                "CP(trigger) > add_cp_threshold AND "
                "unrealized_R > min_add_r AND n_adds < max_adds"
            ),
            stop_condition=(
                "initial: entry_brick.open -/+ 1 brick_size (trigger scale); "
                "trailing: bricks[-2].close once L(trigger) >= trail_activation_run"
            ),
            exit_condition=(
                "RP_seq(trigger) > exit_rp_threshold OR "
                "phase == TERMINAL_EXHAUSTION OR "
                "alignment flips to opposing FULL_* level"
            ),
            invalidation_condition=(
                "macro-scale reversal brick confirms against position direction "
                "(hard override, supersedes all other exit logic)"
            ),
            parameters=parameters,
        )
