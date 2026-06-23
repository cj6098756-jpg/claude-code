"""
BACKTESTING FRAMEWORK — REALITY CONSTRAINTS
===============================================

Every claim made by the model layers above is only as good as its test.
This framework enforces:

    1. HYPOTHESIS-DRIVEN TESTING
       Every backtest run must declare a Hypothesis (testable claim,
       measurable variables, falsification criterion). Untestable claims
       are rejected at construction time.

    2. NO REPAINT
       Signals are only evaluated on CONFIRMED bricks (RenkoBrick), never
       on the PendingBrick. The framework feeds price data tick-by-tick
       (or bar-close-by-bar-close) and only triggers validation/execution
       logic in response to `newly_confirmed` bricks returned by
       RenkoTransform.update() — this structurally prevents lookahead
       and prevents acting on the "active" unconfirmed brick.

    3. DELAYED ENTRY (BRICK CONFIRMATION LAG)
       Entries fill at the CLOSE of the confirming brick, not at the
       price that triggered it. This intentionally models the real-world
       lag between threshold crossing and signal recognition.

    4. SLIPPAGE AND SPREAD
       Configurable fixed or proportional slippage applied to every fill
       (entry, add, exit). Spread is modeled by widening BUY fills up and
       SELL fills down by half the spread.

    5. SYNTHETIC RENKO RECONSTRUCTION ISSUES
       If the backtest is run on BAR data (OHLC) rather than tick data,
       intrabar path is unknown. This framework defaults to a documented
       conservative convention: for each bar, it processes open → high →
       low → close in temporal-plausibility order based on whether the
       bar is bullish (O<C: open,low,high,close) or bearish (O>C: open,
       high,low,close). This is an APPROXIMATION — true tick data should
       be preferred and the framework flags bar-based runs as such in
       the report (`tick_fidelity: "synthetic"` vs `"tick"`).

    6. PARAMETER SENSITIVITY
       `run_sensitivity_sweep()` reruns the backtest across a grid of
       brick-size multipliers to quantify how fragile results are to
       brick_size choice — a single backtest result is NEVER reported
       without this context.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple
import numpy as np

from renko_engine.core.field_model import MultiScaleFieldModel
from renko_engine.physics.continuation_reversal import ContinuationReversalPhysics
from renko_engine.physics.information_theory import InformationTheoryAnalyzer
from renko_engine.engines.signal_validation import SignalValidationEngine
from renko_engine.engines.execution import ExecutionEngine, ExecutionInstruction


@dataclass
class Hypothesis:
    """
    A backtest MUST declare one of these. Untestable hypotheses
    (no measurable variable, no falsification criterion) are rejected.
    """
    statement: str                      # e.g. "Full 3-scale alignment improves
                                         #       trigger-scale continuation rate"
    measurable_variable: str            # e.g. "win_rate", "expectancy_R", "sharpe"
    falsification_criterion: str        # e.g. "reject if win_rate <= 0.5 with p>0.05"

    def validate_declaration(self) -> None:
        if not self.statement or not self.measurable_variable or not self.falsification_criterion:
            raise ValueError(
                "Hypothesis must declare statement, measurable_variable, and "
                "falsification_criterion — untestable hypotheses are rejected."
            )


@dataclass
class FillRecord:
    action: str
    direction: int
    size: float
    requested_price: float
    filled_price: float
    tick_index: int
    reason: str


@dataclass
class BacktestReport:
    hypothesis: Hypothesis
    fills: List[FillRecord]
    total_trades: int
    win_rate: float
    expectancy_r: float
    total_pnl: float
    tick_fidelity: str            # "tick" or "synthetic"
    brick_size_used: Tuple[float, float, float]
    sensitivity_note: str

    def hypothesis_outcome(self) -> str:
        """
        NOTE: This does NOT auto-evaluate statistical significance.
        It reports the measured variable; the caller must apply the
        falsification_criterion declared in the Hypothesis themselves,
        since significance testing requires sample-size-aware methods
        (e.g., binomial test) beyond simple win-rate computation.
        """
        return (
            f"Hypothesis: {self.hypothesis.statement}\n"
            f"Measured {self.hypothesis.measurable_variable}: "
            f"win_rate={self.win_rate:.3f}, expectancy_R={self.expectancy_r:.3f}\n"
            f"Falsification criterion (apply manually): "
            f"{self.hypothesis.falsification_criterion}"
        )


class BacktestEngine:
    """
    Ties together field model, signal validation, execution, and applies
    realistic fill mechanics. Operates strictly on CONFIRMED bricks.
    """

    def __init__(
        self,
        hypothesis: Hypothesis,
        super_brick: float,
        macro_brick: float,
        trigger_brick: float,
        slippage_bps: float = 1.0,
        spread_bps: float = 2.0,
        atr: float = float('nan'),
    ) -> None:
        hypothesis.validate_declaration()
        self.hypothesis = hypothesis

        self.field_model = MultiScaleFieldModel(super_brick, macro_brick, trigger_brick, atr)
        self.trigger_physics = ContinuationReversalPhysics()
        self.macro_info = InformationTheoryAnalyzer()
        self.validator = SignalValidationEngine()
        self.executor = ExecutionEngine()

        self.slippage_bps = slippage_bps
        self.spread_bps = spread_bps
        self.brick_size_used = (super_brick, macro_brick, trigger_brick)

        self.fills: List[FillRecord] = []
        self._open_trade_entry: Optional[float] = None
        self._open_trade_risk: Optional[float] = None
        self._closed_trade_r: List[float] = []

    def run_on_bars(
        self,
        opens: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        timestamps: Optional[np.ndarray] = None,
    ) -> BacktestReport:
        """
        Run on OHLC bar data. tick_fidelity reported as "synthetic"
        because intrabar path is reconstructed, not observed.
        """
        synthetic_ticks, synthetic_ts = self._reconstruct_intrabar_path(
            opens, highs, lows, closes, timestamps
        )
        self._run(synthetic_ticks, synthetic_ts)
        return self._build_report(tick_fidelity="synthetic")

    def run_on_ticks(
        self,
        prices: np.ndarray,
        timestamps: Optional[np.ndarray] = None,
    ) -> BacktestReport:
        """Run on true tick-level data. Preferred — no reconstruction bias."""
        ts = timestamps if timestamps is not None else np.full(len(prices), float('nan'))
        self._run(prices, ts)
        return self._build_report(tick_fidelity="tick")

    # ------------------------------------------------------------------

    def _reconstruct_intrabar_path(
        self,
        opens: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        timestamps: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Conservative synthetic intrabar reconstruction:
            bullish bar (close >= open): open -> low -> high -> close
            bearish bar (close <  open): open -> high -> low -> close
        This is a documented APPROXIMATION of unknown intrabar path.
        """
        ticks = []
        ts_out = []
        n = len(opens)
        ts_src = timestamps if timestamps is not None else np.full(n, float('nan'))

        for i in range(n):
            if closes[i] >= opens[i]:
                seq = [opens[i], lows[i], highs[i], closes[i]]
            else:
                seq = [opens[i], highs[i], lows[i], closes[i]]
            ticks.extend(seq)
            ts_out.extend([ts_src[i]] * 4)

        return np.array(ticks), np.array(ts_out)

    def _run(self, prices: np.ndarray, timestamps: np.ndarray) -> None:
        for i in range(len(prices)):
            price = float(prices[i])
            ts = float(timestamps[i])

            alignment = self.field_model.update(price, ts)
            if alignment is None:
                continue  # no new confirmed brick on this tick — no action

            signal = self.validator.validate(
                self.field_model, self.trigger_physics, self.macro_info
            )
            instruction = self.executor.on_validated_signal(signal, self.field_model, price)

            if instruction.action in ("enter", "add", "exit"):
                self._record_fill(instruction, i)

    def _record_fill(self, instruction: ExecutionInstruction, tick_index: int) -> None:
        filled_price = self._apply_slippage_and_spread(
            instruction.requested_price if hasattr(instruction, "requested_price") else instruction.price,
            instruction.direction,
            instruction.action,
        )

        self.fills.append(FillRecord(
            action=instruction.action,
            direction=instruction.direction,
            size=instruction.size,
            requested_price=instruction.price,
            filled_price=filled_price,
            tick_index=tick_index,
            reason=instruction.reason,
        ))

        if instruction.action == "enter":
            self._open_trade_entry = filled_price
            self._open_trade_risk = abs(filled_price - self.executor.position.stop_price) or 1e-9
        elif instruction.action == "exit" and self._open_trade_entry is not None:
            pnl = (filled_price - self._open_trade_entry) * instruction.direction
            r_multiple = pnl / self._open_trade_risk if self._open_trade_risk else 0.0
            self._closed_trade_r.append(r_multiple)
            self._open_trade_entry = None
            self._open_trade_risk = None

    def _apply_slippage_and_spread(self, price: float, direction: int, action: str) -> float:
        """
        BUY-side actions (entering long / exiting short) pay the ask;
        SELL-side actions (entering short / exiting long) receive the bid.
        Slippage applied symmetrically against the trader.
        """
        is_buy = (action == "enter" and direction == 1) or \
                 (action == "exit" and direction == -1) or \
                 (action == "add" and direction == 1)

        spread_adj = price * (self.spread_bps / 10_000) / 2
        slip_adj = price * (self.slippage_bps / 10_000)

        if is_buy:
            return price + spread_adj + slip_adj
        else:
            return price - spread_adj - slip_adj

    def _build_report(self, tick_fidelity: str) -> BacktestReport:
        n_trades = len(self._closed_trade_r)
        wins = sum(1 for r in self._closed_trade_r if r > 0)
        win_rate = wins / n_trades if n_trades else 0.0
        expectancy = float(np.mean(self._closed_trade_r)) if self._closed_trade_r else 0.0
        total_pnl = float(np.sum(self._closed_trade_r))

        return BacktestReport(
            hypothesis=self.hypothesis,
            fills=self.fills,
            total_trades=n_trades,
            win_rate=win_rate,
            expectancy_r=expectancy,
            total_pnl=total_pnl,
            tick_fidelity=tick_fidelity,
            brick_size_used=self.brick_size_used,
            sensitivity_note=(
                "Single-run result. Run run_sensitivity_sweep() before drawing "
                "conclusions — brick_size choice materially affects outcome."
            ),
        )


def run_sensitivity_sweep(
    hypothesis: Hypothesis,
    base_super: float,
    base_macro: float,
    base_trigger: float,
    multipliers: List[float],
    bar_data: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    timestamps: Optional[np.ndarray] = None,
) -> List[BacktestReport]:
    """
    PARAMETER SENSITIVITY ANALYSIS.

    Reruns the full backtest across `multipliers` applied uniformly to
    all three brick sizes (preserving scale ratios). A result that only
    holds for one specific brick_size is NOT a validated finding —
    robustness across this sweep is the minimum bar for a claim to be
    considered structural rather than coincidental/overfit.
    """
    opens, highs, lows, closes = bar_data
    reports = []
    for m in multipliers:
        engine = BacktestEngine(
            hypothesis=hypothesis,
            super_brick=base_super * m,
            macro_brick=base_macro * m,
            trigger_brick=base_trigger * m,
        )
        report = engine.run_on_bars(opens, highs, lows, closes, timestamps)
        reports.append(report)
    return reports
