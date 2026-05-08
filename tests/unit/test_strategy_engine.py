"""Unit-Tests für die Strategy Engine.

Testet Strategiefilterung, Scoring und Ergebnissortierung.
"""

from datetime import date, timedelta

import pandas as pd
import pytest

from engines.strategy_engine import StrategyEngine, StrategyFilter
from models.trade_suggestion import TradeSuggestion


@pytest.fixture
def strategy_config():
    """Standard-Strategiekonfiguration aus strategies.yaml."""
    return {
        "strategies": {
            "covered_call": {
                "filters": {
                    "min_iv_rank": 25,
                    "max_iv_rank": 100,
                    "min_delta": 0.15,
                    "max_delta": 0.30,
                    "min_dte": 20,
                    "max_dte": 45,
                    "exclude_earnings_days": None,
                },
                "scoring": {
                    "premium_weight": 0.4,
                    "probability_weight": 0.35,
                    "risk_weight": 0.25,
                },
            },
            "cash_secured_put": {
                "filters": {
                    "min_iv_rank": 30,
                    "max_iv_rank": 100,
                    "min_delta": 0.10,
                    "max_delta": 0.25,
                    "min_dte": 20,
                    "max_dte": 45,
                    "exclude_earnings_days": 7,
                },
                "scoring": {
                    "premium_weight": 0.35,
                    "probability_weight": 0.40,
                    "risk_weight": 0.25,
                },
            },
            "wheel": {
                "filters": {
                    "min_iv_rank": 25,
                    "max_iv_rank": 100,
                    "min_delta": 0.15,
                    "max_delta": 0.30,
                    "min_dte": 20,
                    "max_dte": 45,
                    "exclude_earnings_days": None,
                },
                "scoring": {
                    "premium_weight": 0.35,
                    "probability_weight": 0.35,
                    "risk_weight": 0.30,
                },
            },
            "iron_condor": {
                "filters": {
                    "min_iv_rank": 40,
                    "max_iv_rank": 100,
                    "min_delta": 0.10,
                    "max_delta": 0.20,
                    "min_dte": 30,
                    "max_dte": 60,
                    "exclude_earnings_days": None,
                },
                "scoring": {
                    "premium_weight": 0.30,
                    "probability_weight": 0.45,
                    "risk_weight": 0.25,
                },
            },
        }
    }


@pytest.fixture
def engine(strategy_config):
    """StrategyEngine-Instanz mit Standardkonfiguration."""
    return StrategyEngine(strategy_config)


@pytest.fixture
def sample_chain():
    """Beispiel-Optionskette mit verschiedenen Kontrakten."""
    return pd.DataFrame(
        [
            {
                "underlying": "AAPL",
                "strike": 190.0,
                "expiration": date(2024, 3, 15),
                "option_type": "call",
                "bid": 3.50,
                "ask": 3.70,
                "last": 3.60,
                "volume": 500,
                "open_interest": 2000,
                "dte": 30,
                "iv": 0.28,
                "delta": 0.25,
                "gamma": 0.03,
                "theta": -0.05,
                "vega": 0.12,
                "rho": 0.01,
            },
            {
                "underlying": "AAPL",
                "strike": 185.0,
                "expiration": date(2024, 3, 15),
                "option_type": "put",
                "bid": 2.80,
                "ask": 3.00,
                "last": 2.90,
                "volume": 300,
                "open_interest": 1500,
                "dte": 30,
                "iv": 0.30,
                "delta": -0.20,
                "gamma": 0.025,
                "theta": -0.04,
                "vega": 0.11,
                "rho": -0.008,
            },
            {
                "underlying": "MSFT",
                "strike": 400.0,
                "expiration": date(2024, 4, 19),
                "option_type": "call",
                "bid": 5.20,
                "ask": 5.50,
                "last": 5.35,
                "volume": 800,
                "open_interest": 3000,
                "dte": 35,
                "iv": 0.25,
                "delta": 0.22,
                "gamma": 0.02,
                "theta": -0.06,
                "vega": 0.15,
                "rho": 0.012,
            },
            {
                "underlying": "MSFT",
                "strike": 390.0,
                "expiration": date(2024, 4, 19),
                "option_type": "put",
                "bid": 4.10,
                "ask": 4.30,
                "last": 4.20,
                "volume": 600,
                "open_interest": 2500,
                "dte": 35,
                "iv": 0.26,
                "delta": -0.18,
                "gamma": 0.022,
                "theta": -0.055,
                "vega": 0.14,
                "rho": -0.01,
            },
            # Contract outside DTE range
            {
                "underlying": "AAPL",
                "strike": 195.0,
                "expiration": date(2024, 6, 21),
                "option_type": "call",
                "bid": 8.00,
                "ask": 8.30,
                "last": 8.15,
                "volume": 200,
                "open_interest": 1000,
                "dte": 90,
                "iv": 0.32,
                "delta": 0.45,
                "gamma": 0.015,
                "theta": -0.03,
                "vega": 0.18,
                "rho": 0.02,
            },
            # Contract with low delta (outside range for covered call)
            {
                "underlying": "AAPL",
                "strike": 210.0,
                "expiration": date(2024, 3, 15),
                "option_type": "call",
                "bid": 0.50,
                "ask": 0.70,
                "last": 0.60,
                "volume": 100,
                "open_interest": 500,
                "dte": 30,
                "iv": 0.28,
                "delta": 0.05,
                "gamma": 0.01,
                "theta": -0.02,
                "vega": 0.05,
                "rho": 0.003,
            },
        ]
    )


@pytest.fixture
def volatility_data():
    """Volatilitätsdaten für Test-Underlyings."""
    return {
        "AAPL": {"iv_rank": 35.0, "iv_percentile": 40.0, "rating": "mittel"},
        "MSFT": {"iv_rank": 45.0, "iv_percentile": 55.0, "rating": "hoch"},
    }


@pytest.fixture
def volatility_data_low_iv():
    """Volatilitätsdaten mit niedrigem IV Rank."""
    return {
        "AAPL": {"iv_rank": 15.0, "iv_percentile": 20.0, "rating": "niedrig"},
        "MSFT": {"iv_rank": 20.0, "iv_percentile": 25.0, "rating": "niedrig"},
    }


class TestStrategyFilter:
    """Tests für die StrategyFilter Dataclass."""

    def test_create_filter_with_all_fields(self):
        """StrategyFilter kann mit allen Feldern erstellt werden."""
        f = StrategyFilter(
            min_iv_rank=25.0,
            max_iv_rank=100.0,
            min_delta=0.15,
            max_delta=0.30,
            min_dte=20,
            max_dte=45,
            exclude_earnings_within_days=7,
        )
        assert f.min_iv_rank == 25.0
        assert f.max_iv_rank == 100.0
        assert f.min_delta == 0.15
        assert f.max_delta == 0.30
        assert f.min_dte == 20
        assert f.max_dte == 45
        assert f.exclude_earnings_within_days == 7

    def test_create_filter_without_earnings_exclusion(self):
        """StrategyFilter ohne Earnings-Ausschluss (None als Default)."""
        f = StrategyFilter(
            min_iv_rank=25.0,
            max_iv_rank=100.0,
            min_delta=0.15,
            max_delta=0.30,
            min_dte=20,
            max_dte=45,
        )
        assert f.exclude_earnings_within_days is None


class TestStrategyEngineInit:
    """Tests für die StrategyEngine-Initialisierung."""

    def test_engine_loads_filters_from_config(self, engine):
        """Engine lädt Filter korrekt aus der Konfiguration."""
        assert "covered_call" in engine.filters
        assert "cash_secured_put" in engine.filters
        assert "wheel" in engine.filters
        assert "iron_condor" in engine.filters

    def test_covered_call_filter_values(self, engine):
        """Covered Call Filter hat korrekte Werte."""
        f = engine.filters["covered_call"]
        assert f.min_iv_rank == 25.0
        assert f.max_iv_rank == 100.0
        assert f.min_delta == 0.15
        assert f.max_delta == 0.30
        assert f.min_dte == 20
        assert f.max_dte == 45
        assert f.exclude_earnings_within_days is None

    def test_cash_secured_put_filter_values(self, engine):
        """Cash Secured Put Filter hat korrekte Werte."""
        f = engine.filters["cash_secured_put"]
        assert f.min_iv_rank == 30.0
        assert f.min_delta == 0.10
        assert f.max_delta == 0.25
        assert f.exclude_earnings_within_days == 7

    def test_iron_condor_filter_values(self, engine):
        """Iron Condor Filter hat korrekte Werte."""
        f = engine.filters["iron_condor"]
        assert f.min_iv_rank == 40.0
        assert f.min_delta == 0.10
        assert f.max_delta == 0.20
        assert f.min_dte == 30
        assert f.max_dte == 60

    def test_engine_loads_scoring_weights(self, engine):
        """Engine lädt Scoring-Gewichtungen korrekt."""
        assert engine.scoring_weights["covered_call"]["premium"] == 0.4
        assert engine.scoring_weights["covered_call"]["probability"] == 0.35
        assert engine.scoring_weights["covered_call"]["risk"] == 0.25
        assert engine.scoring_weights["cash_secured_put"]["premium"] == 0.35
        assert engine.scoring_weights["cash_secured_put"]["probability"] == 0.40

    def test_engine_with_empty_config(self):
        """Engine mit leerer Konfiguration erzeugt keine Filter."""
        engine = StrategyEngine({})
        assert engine.filters == {}
        assert engine.scoring_weights == {}


class TestScanCoveredCalls:
    """Tests für scan_covered_calls()."""

    def test_returns_only_calls(self, engine, sample_chain, volatility_data):
        """Nur Call-Optionen werden zurückgegeben."""
        results = engine.scan_covered_calls(sample_chain, volatility_data)
        for suggestion in results:
            assert suggestion.option_type == "call"

    def test_filters_by_delta_range(self, engine, sample_chain, volatility_data):
        """Nur Optionen mit Delta 0.15-0.30 werden zurückgegeben."""
        results = engine.scan_covered_calls(sample_chain, volatility_data)
        for suggestion in results:
            assert 0.15 <= abs(suggestion.delta) <= 0.30

    def test_filters_by_dte_range(self, engine, sample_chain, volatility_data):
        """Nur Optionen mit DTE 20-45 werden zurückgegeben."""
        results = engine.scan_covered_calls(sample_chain, volatility_data)
        for suggestion in results:
            assert 20 <= suggestion.dte <= 45

    def test_filters_by_iv_rank(self, engine, sample_chain, volatility_data_low_iv):
        """Optionen mit niedrigem IV Rank werden ausgeschlossen."""
        results = engine.scan_covered_calls(sample_chain, volatility_data_low_iv)
        assert len(results) == 0

    def test_results_sorted_descending_by_score(
        self, engine, sample_chain, volatility_data
    ):
        """Ergebnisse sind absteigend nach combined_score sortiert."""
        results = engine.scan_covered_calls(sample_chain, volatility_data)
        if len(results) > 1:
            for i in range(len(results) - 1):
                assert results[i].combined_score >= results[i + 1].combined_score

    def test_returns_trade_suggestions(self, engine, sample_chain, volatility_data):
        """Ergebnisse sind TradeSuggestion-Instanzen."""
        results = engine.scan_covered_calls(sample_chain, volatility_data)
        for suggestion in results:
            assert isinstance(suggestion, TradeSuggestion)

    def test_strategy_type_is_covered_call(
        self, engine, sample_chain, volatility_data
    ):
        """Alle Ergebnisse haben strategy_type 'covered_call'."""
        results = engine.scan_covered_calls(sample_chain, volatility_data)
        for suggestion in results:
            assert suggestion.strategy_type == "covered_call"

    def test_empty_chain_returns_empty_list(self, engine, volatility_data):
        """Leere Optionskette gibt leere Liste zurück."""
        empty_chain = pd.DataFrame(
            columns=[
                "underlying", "strike", "expiration", "option_type",
                "bid", "ask", "last", "volume", "open_interest",
                "dte", "iv", "delta", "gamma", "theta", "vega", "rho",
            ]
        )
        results = engine.scan_covered_calls(empty_chain, volatility_data)
        assert results == []


class TestScanCashSecuredPuts:
    """Tests für scan_cash_secured_puts()."""

    def test_returns_only_puts(self, engine, sample_chain, volatility_data):
        """Nur Put-Optionen werden zurückgegeben."""
        earnings = {}
        results = engine.scan_cash_secured_puts(
            sample_chain, volatility_data, earnings
        )
        for suggestion in results:
            assert suggestion.option_type == "put"

    def test_filters_by_delta_range(self, engine, sample_chain, volatility_data):
        """Nur Optionen mit Delta 0.10-0.25 werden zurückgegeben."""
        earnings = {}
        results = engine.scan_cash_secured_puts(
            sample_chain, volatility_data, earnings
        )
        for suggestion in results:
            assert 0.10 <= abs(suggestion.delta) <= 0.25

    def test_excludes_earnings_within_7_days(self, engine, sample_chain, volatility_data):
        """Optionen mit Earnings innerhalb von 7 Tagen werden ausgeschlossen."""
        today = date.today()
        earnings = {
            "AAPL": [today + timedelta(days=3)],  # Earnings in 3 days
            "MSFT": [today + timedelta(days=30)],  # Earnings in 30 days (OK)
        }
        results = engine.scan_cash_secured_puts(
            sample_chain, volatility_data, earnings
        )
        # AAPL should be excluded
        for suggestion in results:
            assert suggestion.underlying != "AAPL"

    def test_does_not_exclude_earnings_far_away(
        self, engine, sample_chain, volatility_data
    ):
        """Optionen mit Earnings > 7 Tage entfernt werden nicht ausgeschlossen."""
        today = date.today()
        earnings = {
            "AAPL": [today + timedelta(days=30)],
            "MSFT": [today + timedelta(days=60)],
        }
        results = engine.scan_cash_secured_puts(
            sample_chain, volatility_data, earnings
        )
        # Both should be included (if they pass other filters)
        underlyings = {s.underlying for s in results}
        # MSFT has iv_rank=45 > 30, so it should pass
        assert "MSFT" in underlyings or len(results) == 0

    def test_strategy_type_is_cash_secured_put(
        self, engine, sample_chain, volatility_data
    ):
        """Alle Ergebnisse haben strategy_type 'cash_secured_put'."""
        earnings = {}
        results = engine.scan_cash_secured_puts(
            sample_chain, volatility_data, earnings
        )
        for suggestion in results:
            assert suggestion.strategy_type == "cash_secured_put"

    def test_iv_rank_filter_at_30(self, engine, sample_chain):
        """Nur Underlyings mit IV Rank > 30 werden einbezogen."""
        vol_data = {
            "AAPL": {"iv_rank": 28.0, "iv_percentile": 30.0, "rating": "mittel"},
            "MSFT": {"iv_rank": 45.0, "iv_percentile": 55.0, "rating": "hoch"},
        }
        earnings = {}
        results = engine.scan_cash_secured_puts(sample_chain, vol_data, earnings)
        for suggestion in results:
            assert suggestion.underlying != "AAPL"


class TestScanWheelStrategy:
    """Tests für scan_wheel_strategy()."""

    def test_returns_only_puts(self, engine, sample_chain, volatility_data):
        """Wheel Strategy gibt nur Puts zurück."""
        results = engine.scan_wheel_strategy(sample_chain, volatility_data)
        for suggestion in results:
            assert suggestion.option_type == "put"

    def test_strategy_type_is_wheel(self, engine, sample_chain, volatility_data):
        """Alle Ergebnisse haben strategy_type 'wheel'."""
        results = engine.scan_wheel_strategy(sample_chain, volatility_data)
        for suggestion in results:
            assert suggestion.strategy_type == "wheel"

    def test_uses_same_filters_as_covered_call(self, engine):
        """Wheel verwendet die gleichen Filter wie Covered Call."""
        wheel_filter = engine.filters["wheel"]
        cc_filter = engine.filters["covered_call"]
        assert wheel_filter.min_iv_rank == cc_filter.min_iv_rank
        assert wheel_filter.min_delta == cc_filter.min_delta
        assert wheel_filter.max_delta == cc_filter.max_delta
        assert wheel_filter.min_dte == cc_filter.min_dte
        assert wheel_filter.max_dte == cc_filter.max_dte


class TestScanIronCondors:
    """Tests für scan_iron_condors()."""

    def test_filters_by_higher_iv_rank(self, engine, sample_chain, volatility_data):
        """Iron Condor erfordert IV Rank > 40."""
        results = engine.scan_iron_condors(sample_chain, volatility_data)
        for suggestion in results:
            assert suggestion.iv_rank >= 40.0

    def test_filters_by_delta_range(self, engine, sample_chain, volatility_data):
        """Iron Condor filtert Delta 0.10-0.20."""
        results = engine.scan_iron_condors(sample_chain, volatility_data)
        for suggestion in results:
            assert 0.10 <= abs(suggestion.delta) <= 0.20

    def test_filters_by_dte_range(self, engine, sample_chain, volatility_data):
        """Iron Condor filtert DTE 30-60."""
        results = engine.scan_iron_condors(sample_chain, volatility_data)
        for suggestion in results:
            assert 30 <= suggestion.dte <= 60

    def test_strategy_type_is_iron_condor(
        self, engine, sample_chain, volatility_data
    ):
        """Alle Ergebnisse haben strategy_type 'iron_condor'."""
        results = engine.scan_iron_condors(sample_chain, volatility_data)
        for suggestion in results:
            assert suggestion.strategy_type == "iron_condor"


class TestCalculateCombinedScore:
    """Tests für calculate_combined_score()."""

    def test_score_range_0_to_100(self, engine):
        """Score liegt immer im Bereich 0-100."""
        score = engine.calculate_combined_score(0.5, 0.7, 0.6)
        assert 0.0 <= score <= 100.0

    def test_max_score_with_all_ones(self, engine):
        """Maximaler Score bei allen Eingaben = 1.0."""
        score = engine.calculate_combined_score(1.0, 1.0, 1.0)
        assert score == 100.0

    def test_min_score_with_all_zeros(self, engine):
        """Minimaler Score bei allen Eingaben = 0.0."""
        score = engine.calculate_combined_score(0.0, 0.0, 0.0)
        assert score == 0.0

    def test_custom_weights(self, engine):
        """Score mit benutzerdefinierten Gewichtungen."""
        weights = {"premium": 0.5, "probability": 0.3, "risk": 0.2}
        score = engine.calculate_combined_score(1.0, 0.0, 0.0, weights)
        assert score == 50.0

    def test_score_is_rounded(self, engine):
        """Score wird auf 2 Dezimalstellen gerundet."""
        score = engine.calculate_combined_score(0.333, 0.666, 0.999)
        # Check it's rounded to 2 decimal places
        assert score == round(score, 2)

    def test_covered_call_weights(self, engine):
        """Covered Call Gewichtung: premium=0.4, probability=0.35, risk=0.25."""
        weights = {"premium": 0.4, "probability": 0.35, "risk": 0.25}
        score = engine.calculate_combined_score(0.8, 0.7, 0.6, weights)
        expected = (0.4 * 0.8 + 0.35 * 0.7 + 0.25 * 0.6) * 100
        assert score == round(expected, 2)

    def test_cash_secured_put_weights(self, engine):
        """Cash Secured Put Gewichtung: premium=0.35, probability=0.40, risk=0.25."""
        weights = {"premium": 0.35, "probability": 0.40, "risk": 0.25}
        score = engine.calculate_combined_score(0.8, 0.7, 0.6, weights)
        expected = (0.35 * 0.8 + 0.40 * 0.7 + 0.25 * 0.6) * 100
        assert score == round(expected, 2)

    def test_inputs_clamped_to_valid_range(self, engine):
        """Eingaben > 1.0 oder < 0.0 werden auf [0, 1] begrenzt."""
        score_over = engine.calculate_combined_score(1.5, 1.5, 1.5)
        score_max = engine.calculate_combined_score(1.0, 1.0, 1.0)
        assert score_over == score_max

        score_under = engine.calculate_combined_score(-0.5, -0.5, -0.5)
        score_min = engine.calculate_combined_score(0.0, 0.0, 0.0)
        assert score_under == score_min


class TestResultsSorting:
    """Tests für die Sortierung der Ergebnisse."""

    def test_covered_calls_sorted_descending(
        self, engine, sample_chain, volatility_data
    ):
        """Covered Call Ergebnisse sind absteigend nach Score sortiert."""
        results = engine.scan_covered_calls(sample_chain, volatility_data)
        scores = [s.combined_score for s in results]
        assert scores == sorted(scores, reverse=True)

    def test_cash_secured_puts_sorted_descending(
        self, engine, sample_chain, volatility_data
    ):
        """Cash Secured Put Ergebnisse sind absteigend nach Score sortiert."""
        results = engine.scan_cash_secured_puts(
            sample_chain, volatility_data, {}
        )
        scores = [s.combined_score for s in results]
        assert scores == sorted(scores, reverse=True)

    def test_iron_condors_sorted_descending(
        self, engine, sample_chain, volatility_data
    ):
        """Iron Condor Ergebnisse sind absteigend nach Score sortiert."""
        results = engine.scan_iron_condors(sample_chain, volatility_data)
        scores = [s.combined_score for s in results]
        assert scores == sorted(scores, reverse=True)


class TestTradeSuggestionFields:
    """Tests für die Vollständigkeit der TradeSuggestion-Felder."""

    def test_all_fields_populated(self, engine, sample_chain, volatility_data):
        """Alle Pflichtfelder einer TradeSuggestion sind befüllt."""
        results = engine.scan_covered_calls(sample_chain, volatility_data)
        for suggestion in results:
            assert suggestion.underlying is not None
            assert suggestion.strike > 0
            assert suggestion.expiration is not None
            assert suggestion.option_type in ("call", "put")
            assert suggestion.strategy_type is not None
            assert suggestion.premium_bid >= 0
            assert suggestion.delta is not None
            assert suggestion.iv_rank >= 0
            assert suggestion.dte > 0
            assert 0.0 <= suggestion.probability_of_profit <= 1.0
            assert suggestion.expected_value is not None
            assert 0.0 <= suggestion.combined_score <= 100.0

    def test_iv_rank_from_volatility_data(
        self, engine, sample_chain, volatility_data
    ):
        """iv_rank in TradeSuggestion stammt aus volatility_data."""
        results = engine.scan_covered_calls(sample_chain, volatility_data)
        for suggestion in results:
            expected_iv_rank = volatility_data[suggestion.underlying]["iv_rank"]
            assert suggestion.iv_rank == expected_iv_rank
