"""Unit-Tests für die Backtesting Engine.

Testet BacktestConfig, BacktestResult, BacktestingEngine und Metriken.
"""

import numpy as np
import pandas as pd
import pytest
from datetime import datetime

from backtesting.simulator import BacktestConfig, BacktestResult, BacktestingEngine
from backtesting.metrics import (
    calculate_metrics,
    _calculate_cagr,
    _calculate_sharpe_ratio,
    _calculate_max_drawdown,
    _calculate_win_rate,
    _calculate_profit_factor,
)


# ============================================================================
# Test Fixtures
# ============================================================================


@pytest.fixture
def basic_config():
    """Einfache Backtest-Konfiguration."""
    return BacktestConfig(
        strategy_type="cash_secured_put",
        start_date="2023-01-01",
        end_date="2023-12-31",
        initial_capital=100000.0,
        slippage_pct=0.001,
        commission_per_contract=0.65,
        enable_rolling=True,
    )


@pytest.fixture
def no_fees_config():
    """Konfiguration ohne Gebühren."""
    return BacktestConfig(
        strategy_type="cash_secured_put",
        start_date="2023-01-01",
        end_date="2023-12-31",
        initial_capital=100000.0,
        slippage_pct=0.0,
        commission_per_contract=0.0,
        enable_rolling=False,
    )


@pytest.fixture
def sample_historical_chains():
    """Beispiel-Optionsketten für Backtesting."""
    dates = pd.date_range("2023-01-02", periods=50, freq="B")
    rows = []
    for d in dates:
        # Put-Option mit 30 DTE
        rows.append({
            "date": d,
            "underlying": "SPY",
            "strike": 380.0,
            "expiration": d + pd.Timedelta(days=30),
            "option_type": "put",
            "bid": 2.50,
            "ask": 2.70,
            "delta": -0.20,
            "dte": 30,
            "spot_price": 400.0,
        })
        # Call-Option
        rows.append({
            "date": d,
            "underlying": "SPY",
            "strike": 420.0,
            "expiration": d + pd.Timedelta(days=30),
            "option_type": "call",
            "bid": 1.80,
            "ask": 2.00,
            "delta": 0.25,
            "dte": 30,
            "spot_price": 400.0,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def sample_historical_prices():
    """Beispiel-Kursdaten für Backtesting."""
    dates = pd.date_range("2023-01-02", periods=252, freq="B")
    # Leicht steigender Kurs mit etwas Volatilität
    np.random.seed(42)
    prices = 400.0 + np.cumsum(np.random.normal(0.05, 1.0, len(dates)))
    rows = [{"date": d, "underlying": "SPY", "close": p} for d, p in zip(dates, prices)]
    return pd.DataFrame(rows)


@pytest.fixture
def simple_equity_curve():
    """Einfache Equity Curve für Metrik-Tests."""
    dates = pd.date_range("2023-01-02", periods=252, freq="B")
    # Stetig steigend: 100000 → 112000 (12% Rendite über 1 Jahr)
    values = np.linspace(100000, 112000, 252)
    return pd.Series(values, index=dates, name="portfolio_value")


@pytest.fixture
def drawdown_equity_curve():
    """Equity Curve mit deutlichem Drawdown."""
    dates = pd.date_range("2023-01-02", periods=100, freq="B")
    # Steigt auf 110000, fällt auf 90000, erholt sich auf 105000
    values = (
        list(np.linspace(100000, 110000, 30))
        + list(np.linspace(110000, 90000, 30))
        + list(np.linspace(90000, 105000, 40))
    )
    return pd.Series(values, index=dates, name="portfolio_value")


@pytest.fixture
def sample_trades():
    """Beispiel-Trades für Metrik-Tests."""
    return pd.DataFrame({
        "entry_date": pd.date_range("2023-01-02", periods=10, freq="30B"),
        "exit_date": pd.date_range("2023-02-01", periods=10, freq="30B"),
        "underlying": ["SPY"] * 10,
        "strike": [380.0] * 10,
        "option_type": ["put"] * 10,
        "premium": [2.5] * 10,
        "exit_price": [0.0, 0.5, 0.0, 1.0, 0.0, 3.0, 0.0, 0.0, 2.0, 0.0],
        "pnl": [250.0, 200.0, 250.0, 150.0, 250.0, -50.0, 250.0, 250.0, 50.0, 250.0],
        "commission": [1.30] * 10,
    })


# ============================================================================
# Tests: BacktestConfig Dataclass
# ============================================================================


class TestBacktestConfig:
    """Tests für BacktestConfig."""

    def test_default_values(self):
        """Standardwerte werden korrekt gesetzt."""
        config = BacktestConfig(
            strategy_type="covered_call",
            start_date="2023-01-01",
            end_date="2023-12-31",
            initial_capital=50000.0,
        )
        assert config.slippage_pct == 0.001
        assert config.commission_per_contract == 0.65
        assert config.enable_rolling is True

    def test_custom_values(self):
        """Benutzerdefinierte Werte werden korrekt gesetzt."""
        config = BacktestConfig(
            strategy_type="iron_condor",
            start_date="2022-06-01",
            end_date="2023-06-01",
            initial_capital=200000.0,
            slippage_pct=0.002,
            commission_per_contract=1.00,
            enable_rolling=False,
        )
        assert config.strategy_type == "iron_condor"
        assert config.initial_capital == 200000.0
        assert config.slippage_pct == 0.002
        assert config.commission_per_contract == 1.00
        assert config.enable_rolling is False


# ============================================================================
# Tests: Metrics (backtesting/metrics.py)
# ============================================================================


class TestCAGR:
    """Tests für CAGR-Berechnung."""

    def test_positive_return(self, simple_equity_curve):
        """CAGR für positive Rendite."""
        cagr = _calculate_cagr(simple_equity_curve)
        # 12% über ~1 Jahr → CAGR ≈ 0.12
        assert 0.10 < cagr < 0.14

    def test_zero_return(self):
        """CAGR bei unverändertem Kapital ist 0."""
        dates = pd.date_range("2023-01-02", periods=252, freq="B")
        flat = pd.Series([100000.0] * 252, index=dates)
        cagr = _calculate_cagr(flat)
        assert cagr == 0.0

    def test_negative_return(self):
        """CAGR für negative Rendite."""
        dates = pd.date_range("2023-01-02", periods=252, freq="B")
        declining = pd.Series(np.linspace(100000, 80000, 252), index=dates)
        cagr = _calculate_cagr(declining)
        assert cagr < 0

    def test_short_series(self):
        """CAGR für zu kurze Serie ist 0."""
        short = pd.Series([100000.0])
        assert _calculate_cagr(short) == 0.0

    def test_known_value(self):
        """CAGR für bekannten Wert: 100000 → 200000 in 252*3 Tagen (3 Jahre)."""
        dates = pd.date_range("2020-01-02", periods=756, freq="B")
        # Verdopplung in 3 Jahren: CAGR = 2^(1/3) - 1 ≈ 0.26
        values = np.linspace(100000, 200000, 756)
        curve = pd.Series(values, index=dates)
        cagr = _calculate_cagr(curve)
        expected = (200000 / 100000) ** (1.0 / 3.0) - 1
        assert abs(cagr - expected) < 0.01


class TestSharpeRatio:
    """Tests für Sharpe Ratio Berechnung."""

    def test_positive_sharpe(self, simple_equity_curve):
        """Sharpe Ratio für stetig steigende Equity Curve ist positiv."""
        sharpe = _calculate_sharpe_ratio(simple_equity_curve)
        assert sharpe > 0

    def test_flat_curve_zero_sharpe(self):
        """Sharpe Ratio für flache Curve ist 0 (std = 0)."""
        dates = pd.date_range("2023-01-02", periods=100, freq="B")
        flat = pd.Series([100000.0] * 100, index=dates)
        sharpe = _calculate_sharpe_ratio(flat)
        assert sharpe == 0.0

    def test_short_series(self):
        """Sharpe Ratio für zu kurze Serie ist 0."""
        short = pd.Series([100000.0, 101000.0])
        assert _calculate_sharpe_ratio(short) == 0.0


class TestMaxDrawdown:
    """Tests für Max Drawdown Berechnung."""

    def test_drawdown_with_decline(self, drawdown_equity_curve):
        """Max Drawdown bei deutlichem Rückgang."""
        max_dd = _calculate_max_drawdown(drawdown_equity_curve)
        # Peak 110000, Trough 90000 → DD = (90000-110000)/110000 ≈ -0.1818
        assert max_dd < 0
        assert abs(max_dd - (-20000 / 110000)) < 0.01

    def test_no_drawdown(self):
        """Max Drawdown bei stetig steigender Curve ist 0."""
        dates = pd.date_range("2023-01-02", periods=100, freq="B")
        rising = pd.Series(np.linspace(100000, 120000, 100), index=dates)
        max_dd = _calculate_max_drawdown(rising)
        assert max_dd >= -1e-10  # Numerisch nahe 0

    def test_total_loss(self):
        """Max Drawdown bei totalem Verlust."""
        dates = pd.date_range("2023-01-02", periods=10, freq="B")
        crash = pd.Series([100000, 90000, 80000, 50000, 30000, 10000, 5000, 3000, 1000, 500], index=dates)
        max_dd = _calculate_max_drawdown(crash)
        assert max_dd < -0.99


class TestWinRate:
    """Tests für Win Rate Berechnung."""

    def test_all_winners(self):
        """Win Rate bei nur Gewinn-Trades ist 100%."""
        trades = pd.DataFrame({"pnl": [100, 200, 50, 300]})
        assert _calculate_win_rate(trades) == 100.0

    def test_all_losers(self):
        """Win Rate bei nur Verlust-Trades ist 0%."""
        trades = pd.DataFrame({"pnl": [-100, -200, -50]})
        assert _calculate_win_rate(trades) == 0.0

    def test_mixed_trades(self, sample_trades):
        """Win Rate bei gemischten Trades."""
        win_rate = _calculate_win_rate(sample_trades)
        # 9 Gewinner, 1 Verlierer → 90%
        assert win_rate == 90.0

    def test_empty_trades(self):
        """Win Rate bei leeren Trades ist 0."""
        trades = pd.DataFrame(columns=["pnl"])
        assert _calculate_win_rate(trades) == 0.0


class TestProfitFactor:
    """Tests für Profit Factor Berechnung."""

    def test_profitable_system(self, sample_trades):
        """Profit Factor für profitables System > 1."""
        pf = _calculate_profit_factor(sample_trades)
        assert pf > 1.0

    def test_no_losses(self):
        """Profit Factor ohne Verluste ist inf."""
        trades = pd.DataFrame({"pnl": [100, 200, 300]})
        pf = _calculate_profit_factor(trades)
        assert pf == float("inf")

    def test_no_profits(self):
        """Profit Factor ohne Gewinne ist 0."""
        trades = pd.DataFrame({"pnl": [-100, -200, -300]})
        pf = _calculate_profit_factor(trades)
        assert pf == 0.0

    def test_equal_profit_loss(self):
        """Profit Factor bei gleichen Gewinnen und Verlusten ist 1."""
        trades = pd.DataFrame({"pnl": [100, -100, 200, -200]})
        pf = _calculate_profit_factor(trades)
        assert pf == 1.0

    def test_empty_trades(self):
        """Profit Factor bei leeren Trades ist 0."""
        trades = pd.DataFrame(columns=["pnl"])
        assert _calculate_profit_factor(trades) == 0.0


class TestCalculateMetrics:
    """Tests für die kombinierte calculate_metrics Funktion."""

    def test_returns_all_keys(self, simple_equity_curve, sample_trades):
        """calculate_metrics gibt alle erwarteten Schlüssel zurück."""
        metrics = calculate_metrics(simple_equity_curve, sample_trades)
        assert "cagr" in metrics
        assert "sharpe_ratio" in metrics
        assert "max_drawdown" in metrics
        assert "win_rate" in metrics
        assert "profit_factor" in metrics

    def test_metrics_types(self, simple_equity_curve, sample_trades):
        """Alle Metriken sind float-Werte."""
        metrics = calculate_metrics(simple_equity_curve, sample_trades)
        for key, value in metrics.items():
            assert isinstance(value, float), f"{key} is not float: {type(value)}"


# ============================================================================
# Tests: BacktestingEngine
# ============================================================================


class TestBacktestingEngine:
    """Tests für die BacktestingEngine Klasse."""

    def test_initialization(self, basic_config):
        """Engine wird korrekt initialisiert."""
        engine = BacktestingEngine(basic_config)
        assert engine.config == basic_config

    def test_run_backtest_returns_result(
        self, basic_config, sample_historical_chains, sample_historical_prices
    ):
        """run_backtest gibt ein BacktestResult zurück."""
        engine = BacktestingEngine(basic_config)
        result = engine.run_backtest(sample_historical_chains, sample_historical_prices)
        assert isinstance(result, BacktestResult)

    def test_result_has_equity_curve(
        self, basic_config, sample_historical_chains, sample_historical_prices
    ):
        """Ergebnis enthält eine Equity Curve als pd.Series."""
        engine = BacktestingEngine(basic_config)
        result = engine.run_backtest(sample_historical_chains, sample_historical_prices)
        assert isinstance(result.equity_curve, pd.Series)
        assert len(result.equity_curve) > 0

    def test_result_has_trades_dataframe(
        self, basic_config, sample_historical_chains, sample_historical_prices
    ):
        """Ergebnis enthält ein Trades DataFrame."""
        engine = BacktestingEngine(basic_config)
        result = engine.run_backtest(sample_historical_chains, sample_historical_prices)
        assert isinstance(result.trades, pd.DataFrame)

    def test_result_metrics_are_finite(
        self, basic_config, sample_historical_chains, sample_historical_prices
    ):
        """Alle Metriken im Ergebnis sind endliche Zahlen."""
        engine = BacktestingEngine(basic_config)
        result = engine.run_backtest(sample_historical_chains, sample_historical_prices)
        assert np.isfinite(result.cagr)
        assert np.isfinite(result.sharpe_ratio)
        assert np.isfinite(result.max_drawdown)
        assert np.isfinite(result.win_rate)
        # profit_factor kann inf sein wenn keine Verluste
        assert result.profit_factor >= 0

    def test_deterministic_results(
        self, basic_config, sample_historical_chains, sample_historical_prices
    ):
        """Zwei Durchläufe mit gleichen Eingaben liefern identische Ergebnisse."""
        engine = BacktestingEngine(basic_config)
        result1 = engine.run_backtest(sample_historical_chains, sample_historical_prices)
        result2 = engine.run_backtest(sample_historical_chains, sample_historical_prices)

        assert result1.cagr == result2.cagr
        assert result1.sharpe_ratio == result2.sharpe_ratio
        assert result1.max_drawdown == result2.max_drawdown
        assert result1.win_rate == result2.win_rate
        assert result1.profit_factor == result2.profit_factor
        pd.testing.assert_series_equal(result1.equity_curve, result2.equity_curve)

    def test_fees_reduce_returns(
        self, basic_config, no_fees_config, sample_historical_chains, sample_historical_prices
    ):
        """Backtest mit Gebühren liefert niedrigere oder gleiche Rendite."""
        engine_fees = BacktestingEngine(basic_config)
        engine_no_fees = BacktestingEngine(no_fees_config)

        result_fees = engine_fees.run_backtest(
            sample_historical_chains, sample_historical_prices
        )
        result_no_fees = engine_no_fees.run_backtest(
            sample_historical_chains, sample_historical_prices
        )

        # Endwert mit Gebühren sollte <= Endwert ohne Gebühren sein
        final_with_fees = result_fees.equity_curve.iloc[-1]
        final_without_fees = result_no_fees.equity_curve.iloc[-1]
        assert final_with_fees <= final_without_fees + 1e-6

    def test_equity_curve_starts_at_initial_capital(
        self, basic_config, sample_historical_chains, sample_historical_prices
    ):
        """Equity Curve beginnt beim Anfangskapital."""
        engine = BacktestingEngine(basic_config)
        result = engine.run_backtest(sample_historical_chains, sample_historical_prices)
        # Erster Wert sollte nahe am Anfangskapital sein
        assert abs(result.equity_curve.iloc[0] - basic_config.initial_capital) < 1000


class TestSimulateRolling:
    """Tests für die Rolling-Simulation."""

    def test_rolling_with_valid_chain(self, basic_config):
        """Rolling mit gültiger Optionskette."""
        engine = BacktestingEngine(basic_config)

        position = {
            "underlying": "SPY",
            "strike": 380.0,
            "option_type": "put",
            "expiration": pd.Timestamp("2023-02-17"),
            "premium": 2.50,
            "entry_date": pd.Timestamp("2023-01-15"),
        }

        next_chain = pd.DataFrame({
            "underlying": ["SPY", "SPY", "SPY"],
            "strike": [375.0, 380.0, 385.0],
            "option_type": ["put", "put", "put"],
            "expiration": [
                pd.Timestamp("2023-03-17"),
                pd.Timestamp("2023-03-17"),
                pd.Timestamp("2023-03-17"),
            ],
            "bid": [2.80, 3.00, 3.20],
            "ask": [3.00, 3.20, 3.40],
            "dte": [28, 28, 28],
            "delta": [-0.18, -0.22, -0.26],
        })

        result = engine.simulate_rolling(position, next_chain)
        assert result["rolled"] is True
        assert result["new_position"] is not None
        assert result["new_position"]["strike"] == 380.0  # Gleicher Strike
        assert result["roll_credit"] != 0

    def test_rolling_with_empty_chain(self, basic_config):
        """Rolling mit leerer Optionskette schlägt fehl."""
        engine = BacktestingEngine(basic_config)

        position = {
            "underlying": "SPY",
            "strike": 380.0,
            "option_type": "put",
            "expiration": pd.Timestamp("2023-02-17"),
            "premium": 2.50,
            "entry_date": pd.Timestamp("2023-01-15"),
        }

        empty_chain = pd.DataFrame(columns=[
            "underlying", "strike", "option_type", "expiration", "bid", "ask", "dte", "delta"
        ])

        result = engine.simulate_rolling(position, empty_chain)
        assert result["rolled"] is False

    def test_rolling_commission_applied(self, basic_config):
        """Rolling berücksichtigt doppelte Kommission (Schließen + Öffnen)."""
        engine = BacktestingEngine(basic_config)

        position = {
            "underlying": "SPY",
            "strike": 380.0,
            "option_type": "put",
            "expiration": pd.Timestamp("2023-02-17"),
            "premium": 2.50,
            "entry_date": pd.Timestamp("2023-01-15"),
        }

        next_chain = pd.DataFrame({
            "underlying": ["SPY"],
            "strike": [380.0],
            "option_type": ["put"],
            "expiration": [pd.Timestamp("2023-03-17")],
            "bid": [3.00],
            "ask": [3.20],
            "dte": [28],
            "delta": [-0.22],
        })

        result = engine.simulate_rolling(position, next_chain)
        assert result["rolled"] is True
        # Kommission = 2 * 0.65 = 1.30
        expected_commission = basic_config.commission_per_contract * 2
        assert result["new_position"]["commission"] == expected_commission


class TestSlippage:
    """Tests für Slippage-Berechnung."""

    def test_sell_slippage_reduces_price(self, basic_config):
        """Slippage beim Verkauf reduziert den erhaltenen Preis."""
        engine = BacktestingEngine(basic_config)
        price = 3.00
        adjusted = engine._apply_slippage(price, is_sell=True)
        assert adjusted < price
        assert adjusted == price * (1 - basic_config.slippage_pct)

    def test_buy_slippage_increases_price(self, basic_config):
        """Slippage beim Kauf erhöht den gezahlten Preis."""
        engine = BacktestingEngine(basic_config)
        price = 3.00
        adjusted = engine._apply_slippage(price, is_sell=False)
        assert adjusted > price
        assert adjusted == price * (1 + basic_config.slippage_pct)

    def test_zero_slippage(self, no_fees_config):
        """Keine Slippage bei slippage_pct = 0."""
        engine = BacktestingEngine(no_fees_config)
        price = 3.00
        assert engine._apply_slippage(price, is_sell=True) == price
        assert engine._apply_slippage(price, is_sell=False) == price


class TestITMCheck:
    """Tests für ITM-Prüfung."""

    def test_put_itm(self, basic_config):
        """Put ist ITM wenn Spot < Strike."""
        engine = BacktestingEngine(basic_config)
        position = {"strike": 400.0, "option_type": "put"}
        assert engine._is_itm(position, spot=390.0) is True

    def test_put_otm(self, basic_config):
        """Put ist OTM wenn Spot > Strike."""
        engine = BacktestingEngine(basic_config)
        position = {"strike": 400.0, "option_type": "put"}
        assert engine._is_itm(position, spot=410.0) is False

    def test_call_itm(self, basic_config):
        """Call ist ITM wenn Spot > Strike."""
        engine = BacktestingEngine(basic_config)
        position = {"strike": 400.0, "option_type": "call"}
        assert engine._is_itm(position, spot=410.0) is True

    def test_call_otm(self, basic_config):
        """Call ist OTM wenn Spot < Strike."""
        engine = BacktestingEngine(basic_config)
        position = {"strike": 400.0, "option_type": "call"}
        assert engine._is_itm(position, spot=390.0) is False
