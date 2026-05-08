"""Unit-Tests für den Risk Analyzer.

Testet die Berechnung von Risikokennzahlen (Max Drawdown, VaR, CVaR,
Margin Usage, Portfolio Exposure), Schwellenwert-Warnungen und
Trade-Impact-Simulation.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from engines.risk_analyzer import RiskAnalyzer, RiskMetrics, RiskWarning
from models.trade_suggestion import TradeSuggestion


@pytest.fixture
def default_config():
    """Standard-Konfiguration für den Risk Analyzer."""
    return {
        "margin_threshold": 0.80,
        "var_threshold": 0.05,
        "total_margin": 100_000.0,
    }


@pytest.fixture
def analyzer(default_config):
    """Risk Analyzer mit Standard-Konfiguration."""
    return RiskAnalyzer(default_config)


@pytest.fixture
def sample_portfolio():
    """Beispiel-Portfolio mit offenen Positionen."""
    return pd.DataFrame(
        {
            "underlying": ["AAPL", "MSFT", "SPY"],
            "strategy_type": ["covered_call", "cash_secured_put", "covered_call"],
            "entry_date": [date(2024, 1, 10), date(2024, 1, 12), date(2024, 1, 15)],
            "strike": [190.0, 380.0, 470.0],
            "expiration": [date(2024, 2, 16), date(2024, 2, 16), date(2024, 2, 16)],
            "premium_received": [3.50, 5.20, 4.80],
            "current_value": [2.10, 3.80, 5.50],
            "pnl": [1.40, 1.40, -0.70],
            "pnl_pct": [0.40, 0.27, -0.15],
            "status": ["open", "open", "open"],
        }
    )


@pytest.fixture
def sample_market_data():
    """Beispiel-Marktdaten mit Preiszeitreihe."""
    np.random.seed(42)
    dates = pd.date_range("2023-07-01", periods=252, freq="B")
    # Simuliere einen Kurs mit leichtem Aufwärtstrend und Volatilität
    prices = 100 * np.cumprod(1 + np.random.normal(0.0003, 0.015, 252))
    return pd.DataFrame({"date": dates, "close": prices})


@pytest.fixture
def sample_trade():
    """Beispiel-Handelsvorschlag."""
    return TradeSuggestion(
        underlying="NVDA",
        strike=500.0,
        expiration=date(2024, 3, 15),
        option_type="put",
        strategy_type="cash_secured_put",
        premium_bid=8.50,
        delta=-0.20,
        iv_rank=65.0,
        dte=30,
        probability_of_profit=0.78,
        expected_value=4.20,
        combined_score=72.5,
    )


class TestRiskAnalyzerInit:
    """Tests für die Initialisierung des Risk Analyzers."""

    def test_default_thresholds(self):
        """Standardwerte werden korrekt gesetzt."""
        analyzer = RiskAnalyzer({})
        assert analyzer.margin_threshold == 0.80
        assert analyzer.var_threshold == 0.05
        assert analyzer.total_margin == 100_000.0

    def test_custom_thresholds(self):
        """Benutzerdefinierte Schwellenwerte werden übernommen."""
        config = {
            "margin_threshold": 0.70,
            "var_threshold": 0.03,
            "total_margin": 200_000.0,
        }
        analyzer = RiskAnalyzer(config)
        assert analyzer.margin_threshold == 0.70
        assert analyzer.var_threshold == 0.03
        assert analyzer.total_margin == 200_000.0


class TestCalculateVar:
    """Tests für die VaR-Berechnung (historische Methode)."""

    def test_var_with_normal_returns(self, analyzer):
        """VaR wird korrekt aus normalverteilten Returns berechnet."""
        np.random.seed(123)
        returns = pd.Series(np.random.normal(0.001, 0.02, 1000))
        var = analyzer.calculate_var(returns, confidence=0.95)

        # VaR sollte positiv sein (Verlust)
        assert var > 0
        # Bei Normalverteilung mit sigma=0.02 sollte VaR ca. 0.03 sein
        assert 0.01 < var < 0.06

    def test_var_empty_returns(self, analyzer):
        """VaR ist 0 bei leeren Returns."""
        returns = pd.Series(dtype=float)
        assert analyzer.calculate_var(returns) == 0.0

    def test_var_single_return(self, analyzer):
        """VaR ist 0 bei nur einem Return-Wert."""
        returns = pd.Series([0.01])
        assert analyzer.calculate_var(returns) == 0.0

    def test_var_all_positive_returns(self, analyzer):
        """VaR ist 0 wenn alle Returns positiv sind."""
        returns = pd.Series([0.01, 0.02, 0.03, 0.015, 0.005] * 20)
        var = analyzer.calculate_var(returns)
        assert var == 0.0

    def test_var_with_nan_values(self, analyzer):
        """NaN-Werte werden bei VaR-Berechnung ignoriert."""
        returns = pd.Series([0.01, -0.02, np.nan, -0.03, 0.005, np.nan, -0.01])
        var = analyzer.calculate_var(returns)
        assert var >= 0.0
        assert np.isfinite(var)

    def test_var_confidence_level(self, analyzer):
        """Höheres Konfidenzniveau ergibt höheren VaR."""
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0, 0.02, 500))
        var_95 = analyzer.calculate_var(returns, confidence=0.95)
        var_99 = analyzer.calculate_var(returns, confidence=0.99)
        assert var_99 >= var_95


class TestCalculateCvar:
    """Tests für die CVaR-Berechnung (Expected Shortfall)."""

    def test_cvar_greater_or_equal_var(self, analyzer):
        """CVaR ist immer >= VaR."""
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0, 0.02, 500))
        var = analyzer.calculate_var(returns)
        cvar = analyzer.calculate_cvar(returns)
        assert cvar >= var

    def test_cvar_empty_returns(self, analyzer):
        """CVaR ist 0 bei leeren Returns."""
        returns = pd.Series(dtype=float)
        assert analyzer.calculate_cvar(returns) == 0.0

    def test_cvar_single_return(self, analyzer):
        """CVaR ist 0 bei nur einem Return-Wert."""
        returns = pd.Series([-0.05])
        assert analyzer.calculate_cvar(returns) == 0.0

    def test_cvar_with_known_values(self, analyzer):
        """CVaR wird korrekt als Mittelwert der Tail-Returns berechnet."""
        # Einfaches Beispiel: 20 Returns, davon 1 im 5%-Tail
        returns = pd.Series(
            [-0.10, -0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04,
             0.01, 0.02, 0.03, 0.01, 0.02, 0.01, 0.03, 0.02, 0.01, 0.02]
        )
        cvar = analyzer.calculate_cvar(returns)
        assert cvar > 0
        assert np.isfinite(cvar)

    def test_cvar_with_nan_values(self, analyzer):
        """NaN-Werte werden bei CVaR-Berechnung ignoriert."""
        returns = pd.Series([0.01, -0.05, np.nan, -0.08, 0.02, np.nan, -0.03])
        cvar = analyzer.calculate_cvar(returns)
        assert cvar >= 0.0
        assert np.isfinite(cvar)


class TestCalculateRiskMetrics:
    """Tests für die Gesamtberechnung der Risikokennzahlen."""

    def test_all_metrics_present(self, analyzer, sample_portfolio, sample_market_data):
        """Alle fünf Risikokennzahlen werden berechnet."""
        metrics = analyzer.calculate_risk_metrics(sample_portfolio, sample_market_data)

        assert isinstance(metrics, RiskMetrics)
        assert np.isfinite(metrics.max_drawdown)
        assert np.isfinite(metrics.var_95)
        assert np.isfinite(metrics.cvar_95)
        assert np.isfinite(metrics.margin_usage)
        assert np.isfinite(metrics.portfolio_exposure)

    def test_max_drawdown_non_negative(self, analyzer, sample_portfolio, sample_market_data):
        """Max Drawdown ist nicht-negativ."""
        metrics = analyzer.calculate_risk_metrics(sample_portfolio, sample_market_data)
        assert metrics.max_drawdown >= 0.0

    def test_max_drawdown_at_most_one(self, analyzer, sample_portfolio, sample_market_data):
        """Max Drawdown ist höchstens 1.0 (100%)."""
        metrics = analyzer.calculate_risk_metrics(sample_portfolio, sample_market_data)
        assert metrics.max_drawdown <= 1.0

    def test_margin_usage_range(self, analyzer, sample_portfolio, sample_market_data):
        """Margin Usage liegt zwischen 0 und 1."""
        metrics = analyzer.calculate_risk_metrics(sample_portfolio, sample_market_data)
        assert 0.0 <= metrics.margin_usage <= 1.0

    def test_portfolio_exposure_positive(self, analyzer, sample_portfolio, sample_market_data):
        """Portfolio Exposure ist positiv bei offenen Positionen."""
        metrics = analyzer.calculate_risk_metrics(sample_portfolio, sample_market_data)
        assert metrics.portfolio_exposure > 0

    def test_portfolio_exposure_calculation(self, analyzer, sample_portfolio, sample_market_data):
        """Portfolio Exposure = Summe(Strike * 100) für offene Positionen."""
        metrics = analyzer.calculate_risk_metrics(sample_portfolio, sample_market_data)
        expected_exposure = (190.0 + 380.0 + 470.0) * 100
        assert metrics.portfolio_exposure == expected_exposure

    def test_empty_portfolio(self, analyzer, sample_market_data):
        """Leeres Portfolio ergibt 0 für Margin und Exposure."""
        empty_portfolio = pd.DataFrame(
            columns=[
                "underlying", "strategy_type", "entry_date", "strike",
                "expiration", "premium_received", "current_value",
                "pnl", "pnl_pct", "status",
            ]
        )
        metrics = analyzer.calculate_risk_metrics(empty_portfolio, sample_market_data)
        assert metrics.margin_usage == 0.0
        assert metrics.portfolio_exposure == 0.0

    def test_market_data_with_returns_column(self, analyzer, sample_portfolio):
        """Marktdaten mit 'returns'-Spalte werden direkt verwendet."""
        np.random.seed(42)
        market_data = pd.DataFrame({
            "date": pd.date_range("2023-01-01", periods=100, freq="B"),
            "returns": np.random.normal(0.0005, 0.015, 100),
        })
        metrics = analyzer.calculate_risk_metrics(sample_portfolio, market_data)
        assert np.isfinite(metrics.var_95)
        assert np.isfinite(metrics.cvar_95)


class TestSimulateTradeImpact:
    """Tests für die Trade-Impact-Simulation."""

    def test_exposure_increases(self, analyzer, sample_portfolio, sample_trade):
        """Portfolio Exposure steigt durch neuen Trade."""
        current_metrics = RiskMetrics(
            max_drawdown=0.08,
            var_95=0.03,
            cvar_95=0.045,
            margin_usage=0.40,
            portfolio_exposure=104_000.0,
        )
        new_metrics = analyzer.simulate_trade_impact(
            current_metrics, sample_trade, sample_portfolio
        )
        assert new_metrics.portfolio_exposure > current_metrics.portfolio_exposure

    def test_margin_usage_increases(self, analyzer, sample_portfolio, sample_trade):
        """Margin Usage steigt durch neuen Trade."""
        current_metrics = RiskMetrics(
            max_drawdown=0.08,
            var_95=0.03,
            cvar_95=0.045,
            margin_usage=0.40,
            portfolio_exposure=104_000.0,
        )
        new_metrics = analyzer.simulate_trade_impact(
            current_metrics, sample_trade, sample_portfolio
        )
        assert new_metrics.margin_usage > current_metrics.margin_usage

    def test_max_drawdown_unchanged(self, analyzer, sample_portfolio, sample_trade):
        """Max Drawdown bleibt bei Trade-Simulation unverändert."""
        current_metrics = RiskMetrics(
            max_drawdown=0.08,
            var_95=0.03,
            cvar_95=0.045,
            margin_usage=0.40,
            portfolio_exposure=104_000.0,
        )
        new_metrics = analyzer.simulate_trade_impact(
            current_metrics, sample_trade, sample_portfolio
        )
        assert new_metrics.max_drawdown == current_metrics.max_drawdown

    def test_var_scales_with_exposure(self, analyzer, sample_portfolio, sample_trade):
        """VaR skaliert proportional zur Exposure-Änderung."""
        current_metrics = RiskMetrics(
            max_drawdown=0.08,
            var_95=0.03,
            cvar_95=0.045,
            margin_usage=0.40,
            portfolio_exposure=104_000.0,
        )
        new_metrics = analyzer.simulate_trade_impact(
            current_metrics, sample_trade, sample_portfolio
        )
        # VaR sollte steigen da Exposure steigt
        assert new_metrics.var_95 > current_metrics.var_95

    def test_margin_usage_capped_at_one(self, analyzer, sample_portfolio, sample_trade):
        """Margin Usage wird auf 1.0 begrenzt."""
        current_metrics = RiskMetrics(
            max_drawdown=0.08,
            var_95=0.03,
            cvar_95=0.045,
            margin_usage=0.95,
            portfolio_exposure=104_000.0,
        )
        new_metrics = analyzer.simulate_trade_impact(
            current_metrics, sample_trade, sample_portfolio
        )
        assert new_metrics.margin_usage <= 1.0


class TestCheckThresholds:
    """Tests für die Schwellenwert-Prüfung."""

    def test_no_warnings_below_thresholds(self, analyzer):
        """Keine Warnungen wenn alle Werte unter Schwellenwerten."""
        metrics = RiskMetrics(
            max_drawdown=0.05,
            var_95=0.03,
            cvar_95=0.04,
            margin_usage=0.50,
            portfolio_exposure=50_000.0,
        )
        warnings = analyzer.check_thresholds(metrics)
        assert len(warnings) == 0

    def test_margin_warning_on_breach(self, analyzer):
        """Warnung bei Margin-Überschreitung."""
        metrics = RiskMetrics(
            max_drawdown=0.05,
            var_95=0.03,
            cvar_95=0.04,
            margin_usage=0.85,  # > 0.80 threshold
            portfolio_exposure=50_000.0,
        )
        warnings = analyzer.check_thresholds(metrics)
        assert len(warnings) >= 1
        margin_warnings = [w for w in warnings if w.metric == "margin_usage"]
        assert len(margin_warnings) == 1
        assert margin_warnings[0].current_value == 0.85
        assert margin_warnings[0].threshold == 0.80

    def test_var_warning_on_breach(self, analyzer):
        """Warnung bei VaR-Überschreitung."""
        metrics = RiskMetrics(
            max_drawdown=0.05,
            var_95=0.07,  # > 0.05 threshold
            cvar_95=0.09,
            margin_usage=0.50,
            portfolio_exposure=50_000.0,
        )
        warnings = analyzer.check_thresholds(metrics)
        assert len(warnings) >= 1
        var_warnings = [w for w in warnings if w.metric == "var_95"]
        assert len(var_warnings) == 1
        assert var_warnings[0].current_value == 0.07
        assert var_warnings[0].threshold == 0.05

    def test_both_warnings_on_double_breach(self, analyzer):
        """Beide Warnungen bei doppelter Überschreitung."""
        metrics = RiskMetrics(
            max_drawdown=0.15,
            var_95=0.08,  # > 0.05
            cvar_95=0.12,
            margin_usage=0.90,  # > 0.80
            portfolio_exposure=100_000.0,
        )
        warnings = analyzer.check_thresholds(metrics)
        assert len(warnings) == 2
        metrics_warned = {w.metric for w in warnings}
        assert "margin_usage" in metrics_warned
        assert "var_95" in metrics_warned

    def test_warning_at_exact_threshold(self, analyzer):
        """Keine Warnung bei exaktem Schwellenwert (nur bei Überschreitung)."""
        metrics = RiskMetrics(
            max_drawdown=0.05,
            var_95=0.05,  # == threshold, not exceeded
            cvar_95=0.06,
            margin_usage=0.80,  # == threshold, not exceeded
            portfolio_exposure=50_000.0,
        )
        warnings = analyzer.check_thresholds(metrics)
        assert len(warnings) == 0

    def test_custom_thresholds(self):
        """Benutzerdefinierte Schwellenwerte werden korrekt geprüft."""
        config = {"margin_threshold": 0.60, "var_threshold": 0.02}
        analyzer = RiskAnalyzer(config)
        metrics = RiskMetrics(
            max_drawdown=0.05,
            var_95=0.03,  # > 0.02
            cvar_95=0.04,
            margin_usage=0.65,  # > 0.60
            portfolio_exposure=50_000.0,
        )
        warnings = analyzer.check_thresholds(metrics)
        assert len(warnings) == 2

    def test_warning_contains_message(self, analyzer):
        """Warnungen enthalten eine beschreibende Nachricht."""
        metrics = RiskMetrics(
            max_drawdown=0.05,
            var_95=0.08,
            cvar_95=0.10,
            margin_usage=0.90,
            portfolio_exposure=50_000.0,
        )
        warnings = analyzer.check_thresholds(metrics)
        for warning in warnings:
            assert isinstance(warning, RiskWarning)
            assert len(warning.message) > 0


class TestMaxDrawdown:
    """Tests für die Max-Drawdown-Berechnung."""

    def test_no_drawdown_monotonic_increase(self, analyzer):
        """Kein Drawdown bei monoton steigenden Kursen."""
        market_data = pd.DataFrame({
            "close": [100, 101, 102, 103, 104, 105],
        })
        portfolio = pd.DataFrame(
            columns=[
                "underlying", "strategy_type", "entry_date", "strike",
                "expiration", "premium_received", "current_value",
                "pnl", "pnl_pct", "status",
            ]
        )
        metrics = analyzer.calculate_risk_metrics(portfolio, market_data)
        assert metrics.max_drawdown == 0.0

    def test_known_drawdown(self, analyzer):
        """Bekannter Drawdown wird korrekt berechnet."""
        # Peak bei 100, Trough bei 80 → 20% Drawdown
        market_data = pd.DataFrame({
            "close": [90, 95, 100, 95, 85, 80, 85, 90],
        })
        portfolio = pd.DataFrame(
            columns=[
                "underlying", "strategy_type", "entry_date", "strike",
                "expiration", "premium_received", "current_value",
                "pnl", "pnl_pct", "status",
            ]
        )
        metrics = analyzer.calculate_risk_metrics(portfolio, market_data)
        assert abs(metrics.max_drawdown - 0.20) < 0.001


class TestPortfolioExposure:
    """Tests für die Portfolio-Exposure-Berechnung."""

    def test_only_open_positions_counted(self, analyzer):
        """Nur offene Positionen werden für Exposure gezählt."""
        portfolio = pd.DataFrame({
            "underlying": ["AAPL", "MSFT"],
            "strategy_type": ["covered_call", "cash_secured_put"],
            "entry_date": [date(2024, 1, 10), date(2024, 1, 12)],
            "strike": [190.0, 380.0],
            "expiration": [date(2024, 2, 16), date(2024, 2, 16)],
            "premium_received": [3.50, 5.20],
            "current_value": [2.10, 3.80],
            "pnl": [1.40, 1.40],
            "pnl_pct": [0.40, 0.27],
            "status": ["open", "closed"],  # MSFT is closed
        })
        market_data = pd.DataFrame({"close": [100, 101, 102]})
        metrics = analyzer.calculate_risk_metrics(portfolio, market_data)
        # Only AAPL (open): 190 * 100 = 19000
        assert metrics.portfolio_exposure == 19_000.0
