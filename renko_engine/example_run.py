"""
Smoke-test / demonstration of the full Renko State-Field Engine pipeline
on synthetic price data. Not a validated trading result — illustrates
that all four layers wire together and produce a BacktestReport with
an explicit, falsifiable hypothesis.

Run: python -m renko_engine.example_run
"""

from __future__ import annotations

import numpy as np

from renko_engine.backtest.framework import (
    BacktestEngine,
    Hypothesis,
    run_sensitivity_sweep,
)
from renko_engine.validation.multi_agent import Judge, Jury, Executioner


def synthetic_trending_series(n: int = 4000, seed: int = 7) -> tuple:
    rng = np.random.default_rng(seed)
    drift = 0.0006
    vol = 0.004
    returns = rng.normal(drift, vol, n)
    # inject regime change: choppy mid-section
    returns[n // 3: 2 * n // 3] = rng.normal(0.0, vol * 1.5, n // 3)
    closes = 100 * np.exp(np.cumsum(returns))
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    highs = np.maximum(opens, closes) * (1 + rng.uniform(0, 0.001, n))
    lows = np.minimum(opens, closes) * (1 - rng.uniform(0, 0.001, n))
    return opens, highs, lows, closes


def main() -> None:
    opens, highs, lows, closes = synthetic_trending_series()

    atr = 0.45  # rough scale for this synthetic series
    super_b, macro_b, trigger_b = atr * 3.0, atr * 1.5, atr * 0.5

    hypothesis = Hypothesis(
        statement=(
            "Full 3-scale Renko alignment (super/macro/trigger all agree) "
            "combined with continuation-pressure dominance produces positive "
            "trade expectancy versus chance."
        ),
        measurable_variable="expectancy_R",
        falsification_criterion="reject if mean expectancy_R <= 0 across sensitivity sweep",
    )

    judge = Judge()
    verdict = judge.review_hypothesis(hypothesis, uses_pending_brick=False)
    print("JUDGE verdict:", verdict)
    if not verdict.admitted:
        print("Hypothesis rejected by Judge — halting.")
        return

    engine = BacktestEngine(
        hypothesis=hypothesis,
        super_brick=super_b,
        macro_brick=macro_b,
        trigger_brick=trigger_b,
    )
    report = engine.run_on_bars(opens, highs, lows, closes)
    print("\n--- Single Run Report ---")
    print(report.hypothesis_outcome())
    print(f"total_trades={report.total_trades}, tick_fidelity={report.tick_fidelity}")
    print(report.sensitivity_note)

    print("\n--- Sensitivity Sweep ---")
    sweep_reports = run_sensitivity_sweep(
        hypothesis, super_b, macro_b, trigger_b,
        multipliers=[0.7, 0.85, 1.0, 1.15, 1.3],
        bar_data=(opens, highs, lows, closes),
    )
    for m, r in zip([0.7, 0.85, 1.0, 1.15, 1.3], sweep_reports):
        print(f"  mult={m:.2f}  trades={r.total_trades:3d}  "
              f"win_rate={r.win_rate:.2f}  expectancy_R={r.expectancy_r:+.3f}")

    jury = Jury(min_trades_threshold=5)  # lowered for small synthetic demo
    jury_verdict = jury.compare(sweep_reports)
    print("\nJURY verdict:", jury_verdict)

    if jury_verdict.robust:
        executioner = Executioner()
        spec = executioner.compile(
            name="full_alignment_continuation_v1",
            judge_verdict=verdict,
            jury_verdict=jury_verdict,
            parameters={"super_brick": super_b, "macro_brick": macro_b, "trigger_brick": trigger_b},
        )
        print("\nEXECUTIONER compiled TriggerSpec:")
        print(spec)
    else:
        print("\nJury found result not robust — TriggerSpec NOT compiled.")


if __name__ == "__main__":
    main()
