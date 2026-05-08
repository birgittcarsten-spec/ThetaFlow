"""Unit-Tests für die Kern-Datenmodelle."""

from datetime import date
from pathlib import Path

from models.config_models import PlatformConfig, StrategyConfig
from models.option_contract import OptionContract
from models.portfolio import PortfolioPosition
from models.trade_suggestion import TradeSuggestion


class TestOptionContract:
    """Tests für das OptionContract-Datenmodell."""

    def test_create_basic_contract(self):
        """Erstellt einen Kontrakt mit Pflichtfeldern."""
        contract = OptionContract(
            underlying="AAPL",
            strike=190.0,
            expiration=date(2024, 3, 15),
            option_type="put",
            bid=2.45,
            ask=2.55,
            last=2.50,
            volume=1234,
            open_interest=5678,
            dte=32,
        )
        assert contract.underlying == "AAPL"
        assert contract.strike == 190.0
        assert contract.option_type == "put"
        assert contract.dte == 32

    def test_greeks_default_to_none(self):
        """Greeks sind standardmäßig None (vor Berechnung)."""
        contract = OptionContract(
            underlying="SPY",
            strike=500.0,
            expiration=date(2024, 4, 19),
            option_type="call",
            bid=5.0,
            ask=5.20,
            last=5.10,
            volume=500,
            open_interest=2000,
            dte=45,
        )
        assert contract.iv is None
        assert contract.delta is None
        assert contract.gamma is None
        assert contract.theta is None
        assert contract.vega is None
        assert contract.rho is None

    def test_contract_with_greeks(self):
        """Kontrakt mit berechneten Greeks."""
        contract = OptionContract(
            underlying="MSFT",
            strike=400.0,
            expiration=date(2024, 2, 16),
            option_type="call",
            bid=8.0,
            ask=8.30,
            last=8.15,
            volume=300,
            open_interest=1500,
            dte=20,
            iv=0.28,
            delta=0.45,
            gamma=0.02,
            theta=-0.15,
            vega=0.35,
            rho=0.10,
        )
        assert contract.iv == 0.28
        assert contract.delta == 0.45
        assert contract.gamma == 0.02
        assert contract.theta == -0.15
        assert contract.vega == 0.35
        assert contract.rho == 0.10


class TestTradeSuggestion:
    """Tests für das TradeSuggestion-Datenmodell."""

    def test_create_suggestion_without_ai(self):
        """Erstellt einen Handelsvorschlag ohne AI-Bewertung."""
        suggestion = TradeSuggestion(
            underlying="AAPL",
            strike=185.0,
            expiration=date(2024, 3, 15),
            option_type="put",
            strategy_type="cash_secured_put",
            premium_bid=2.45,
            delta=0.20,
            iv_rank=45.0,
            dte=30,
            probability_of_profit=0.78,
            expected_value=1.52,
            combined_score=72.5,
        )
        assert suggestion.underlying == "AAPL"
        assert suggestion.strategy_type == "cash_secured_put"
        assert suggestion.ai_score is None
        assert suggestion.ai_reasoning is None

    def test_create_suggestion_with_ai(self):
        """Erstellt einen Handelsvorschlag mit AI-Bewertung."""
        suggestion = TradeSuggestion(
            underlying="SPY",
            strike=490.0,
            expiration=date(2024, 4, 19),
            option_type="call",
            strategy_type="covered_call",
            premium_bid=4.80,
            delta=0.25,
            iv_rank=55.0,
            dte=40,
            probability_of_profit=0.82,
            expected_value=3.20,
            combined_score=85.0,
            ai_score=88.5,
            ai_reasoning="Hoher IV Rank bei stabilem Underlying, günstiges Delta.",
        )
        assert suggestion.ai_score == 88.5
        assert "IV Rank" in suggestion.ai_reasoning


class TestPortfolioPosition:
    """Tests für das PortfolioPosition-Datenmodell."""

    def test_create_open_position(self):
        """Erstellt eine offene Position."""
        position = PortfolioPosition(
            underlying="TSLA",
            strategy_type="covered_call",
            entry_date=date(2024, 1, 15),
            strike=250.0,
            expiration=date(2024, 2, 16),
            premium_received=5.50,
            current_value=3.20,
            pnl=2.30,
            pnl_pct=41.8,
            status="open",
        )
        assert position.underlying == "TSLA"
        assert position.status == "open"
        assert position.pnl == 2.30

    def test_create_closed_position(self):
        """Erstellt eine geschlossene Position."""
        position = PortfolioPosition(
            underlying="NVDA",
            strategy_type="cash_secured_put",
            entry_date=date(2024, 1, 2),
            strike=600.0,
            expiration=date(2024, 1, 19),
            premium_received=8.00,
            current_value=0.0,
            pnl=8.00,
            pnl_pct=100.0,
            status="closed",
        )
        assert position.status == "closed"
        assert position.pnl == 8.00

    def test_create_rolled_position(self):
        """Erstellt eine gerollte Position."""
        position = PortfolioPosition(
            underlying="AMZN",
            strategy_type="wheel",
            entry_date=date(2024, 1, 10),
            strike=180.0,
            expiration=date(2024, 2, 16),
            premium_received=4.20,
            current_value=5.50,
            pnl=-1.30,
            pnl_pct=-30.95,
            status="rolled",
        )
        assert position.status == "rolled"
        assert position.pnl < 0


class TestStrategyConfig:
    """Tests für das StrategyConfig-Datenmodell."""

    def test_create_with_defaults(self):
        """Erstellt eine Konfiguration mit Standardwerten."""
        config = StrategyConfig(min_iv_rank=25)
        assert config.min_iv_rank == 25
        assert config.max_iv_rank == 100.0
        assert config.min_delta == 0.10
        assert config.max_delta == 0.30
        assert config.min_dte == 20
        assert config.max_dte == 45
        assert config.exclude_earnings_days is None

    def test_create_with_all_fields(self):
        """Erstellt eine Konfiguration mit allen Feldern."""
        config = StrategyConfig(
            min_iv_rank=30,
            max_iv_rank=80.0,
            min_delta=0.15,
            max_delta=0.25,
            min_dte=25,
            max_dte=50,
            exclude_earnings_days=7,
        )
        assert config.exclude_earnings_days == 7

    def test_validate_valid_config(self):
        """Gültige Konfiguration erzeugt keine Fehler."""
        config = StrategyConfig(min_iv_rank=25)
        errors = config.validate()
        assert errors == []

    def test_validate_negative_iv_rank(self):
        """Negativer IV Rank wird erkannt."""
        config = StrategyConfig(min_iv_rank=-5)
        errors = config.validate()
        assert len(errors) == 1
        assert "min_iv_rank" in errors[0]

    def test_validate_inverted_delta_range(self):
        """Invertierter Delta-Bereich wird erkannt."""
        config = StrategyConfig(min_iv_rank=25, min_delta=0.40, max_delta=0.10)
        errors = config.validate()
        assert any("max_delta" in e for e in errors)

    def test_validate_inverted_dte_range(self):
        """Invertierter DTE-Bereich wird erkannt."""
        config = StrategyConfig(min_iv_rank=25, min_dte=60, max_dte=20)
        errors = config.validate()
        assert any("max_dte" in e for e in errors)

    def test_validate_negative_earnings_days(self):
        """Negative exclude_earnings_days wird erkannt."""
        config = StrategyConfig(min_iv_rank=25, exclude_earnings_days=-3)
        errors = config.validate()
        assert any("exclude_earnings_days" in e for e in errors)


class TestPlatformConfig:
    """Tests für das PlatformConfig-Datenmodell."""

    def test_create_minimal_config(self):
        """Erstellt eine minimale Plattform-Konfiguration."""
        config = PlatformConfig(
            underlyings=["AAPL", "SPY"],
            strategies={"covered_call": StrategyConfig(min_iv_rank=25)},
            risk_thresholds={"margin_threshold": 0.80, "var_threshold": 0.05},
            data_sources={"finnhub": {"enabled": True}},
        )
        assert len(config.underlyings) == 2
        assert "covered_call" in config.strategies
        assert config.data_path == Path("data/")
        assert config.model_path == Path("data/models/")

    def test_validate_valid_config(self):
        """Gültige Konfiguration erzeugt keine Fehler."""
        config = PlatformConfig(
            underlyings=["AAPL"],
            strategies={"covered_call": StrategyConfig(min_iv_rank=25)},
            risk_thresholds={"margin_threshold": 0.80, "var_threshold": 0.05},
            data_sources={},
        )
        errors = config.validate()
        assert errors == []

    def test_validate_empty_underlyings(self):
        """Leere Underlyings-Liste wird erkannt."""
        config = PlatformConfig(
            underlyings=[],
            strategies={},
            risk_thresholds={},
            data_sources={},
        )
        errors = config.validate()
        assert any("underlyings" in e for e in errors)

    def test_validate_invalid_margin_threshold(self):
        """Ungültiger Margin-Schwellenwert wird erkannt."""
        config = PlatformConfig(
            underlyings=["AAPL"],
            strategies={},
            risk_thresholds={"margin_threshold": 1.5},
            data_sources={},
        )
        errors = config.validate()
        assert any("margin_threshold" in e for e in errors)

    def test_validate_invalid_var_threshold(self):
        """Ungültiger VaR-Schwellenwert wird erkannt."""
        config = PlatformConfig(
            underlyings=["AAPL"],
            strategies={},
            risk_thresholds={"var_threshold": -0.1},
            data_sources={},
        )
        errors = config.validate()
        assert any("var_threshold" in e for e in errors)

    def test_validate_propagates_strategy_errors(self):
        """Fehler in Strategiekonfigurationen werden propagiert."""
        config = PlatformConfig(
            underlyings=["AAPL"],
            strategies={"bad_strategy": StrategyConfig(min_iv_rank=-10)},
            risk_thresholds={},
            data_sources={},
        )
        errors = config.validate()
        assert any("bad_strategy" in e for e in errors)

    def test_from_dict(self):
        """Erstellt PlatformConfig aus einem Dictionary."""
        data = {
            "platform": {"version": "1.0.0", "data_path": "data/", "model_path": "data/models/"},
            "underlyings": ["AAPL", "MSFT", "SPY"],
            "strategies": {
                "covered_call": {
                    "min_iv_rank": 25,
                    "min_delta": 0.15,
                    "max_delta": 0.30,
                    "min_dte": 20,
                    "max_dte": 45,
                },
                "cash_secured_put": {
                    "min_iv_rank": 30,
                    "min_delta": 0.10,
                    "max_delta": 0.25,
                    "exclude_earnings_days": 7,
                },
            },
            "risk": {
                "margin_threshold": 0.80,
                "var_threshold": 0.05,
                "max_position_size_pct": 0.10,
            },
            "data_sources": {
                "finnhub": {"enabled": True},
            },
        }
        config = PlatformConfig.from_dict(data)
        assert config.underlyings == ["AAPL", "MSFT", "SPY"]
        assert config.strategies["covered_call"].min_iv_rank == 25
        assert config.strategies["cash_secured_put"].exclude_earnings_days == 7
        assert config.risk_thresholds["margin_threshold"] == 0.80
        assert config.data_path == Path("data/")
