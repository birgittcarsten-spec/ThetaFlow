"""Unit-Tests für die AI Ranking Engine.

Testet das ML-basierte und regelbasierte Ranking von Trade Suggestions.
"""

from datetime import date

import numpy as np
import pytest

from engines.ai_ranking_engine import (
    AIRankingEngine,
    FEATURE_NAMES,
    MARKET_REGIME_MAP,
    RULE_BASED_WEIGHTS,
    RankedSuggestion,
)
from models.trade_suggestion import TradeSuggestion


@pytest.fixture
def sample_suggestion() -> TradeSuggestion:
    """Beispiel-TradeSuggestion für Tests."""
    return TradeSuggestion(
        underlying="AAPL",
        strike=190.0,
        expiration=date(2024, 3, 15),
        option_type="put",
        strategy_type="cash_secured_put",
        premium_bid=2.50,
        delta=-0.20,
        iv_rank=65.0,
        dte=30,
        probability_of_profit=0.75,
        expected_value=120.0,
        combined_score=78.5,
    )


@pytest.fixture
def sample_market_context() -> dict:
    """Beispiel-Marktkontext für Tests."""
    return {
        "sector_performance": {"Technology": 0.02, "Healthcare": -0.01, "Finance": 0.01},
        "market_regime": "bullish",
        "vix": 18.5,
        "historical_volatility": {"AAPL": 0.22, "MSFT": 0.18, "TSLA": 0.45},
    }


@pytest.fixture
def engine() -> AIRankingEngine:
    """AIRankingEngine mit regelbasiertem Fallback (kein Modell vorhanden)."""
    return AIRankingEngine(model_path="nonexistent_model.json")


@pytest.fixture
def multiple_suggestions() -> list[TradeSuggestion]:
    """Mehrere TradeSuggestions mit unterschiedlichen Eigenschaften."""
    return [
        TradeSuggestion(
            underlying="AAPL",
            strike=190.0,
            expiration=date(2024, 3, 15),
            option_type="put",
            strategy_type="cash_secured_put",
            premium_bid=2.50,
            delta=-0.20,
            iv_rank=65.0,
            dte=30,
            probability_of_profit=0.75,
            expected_value=120.0,
            combined_score=78.5,
        ),
        TradeSuggestion(
            underlying="MSFT",
            strike=400.0,
            expiration=date(2024, 3, 15),
            option_type="call",
            strategy_type="covered_call",
            premium_bid=3.00,
            delta=0.25,
            iv_rank=45.0,
            dte=35,
            probability_of_profit=0.80,
            expected_value=180.0,
            combined_score=82.0,
        ),
        TradeSuggestion(
            underlying="TSLA",
            strike=250.0,
            expiration=date(2024, 4, 19),
            option_type="put",
            strategy_type="cash_secured_put",
            premium_bid=8.00,
            delta=-0.35,
            iv_rank=80.0,
            dte=65,
            probability_of_profit=0.55,
            expected_value=-50.0,
            combined_score=60.0,
        ),
    ]


class TestAIRankingEngineInit:
    """Tests für die Initialisierung der AIRankingEngine."""

    def test_init_without_model(self, engine: AIRankingEngine):
        """Engine initialisiert sich korrekt ohne Modell (Fallback)."""
        assert engine.model is None
        assert engine._use_model is False

    def test_init_with_nonexistent_path(self):
        """Engine fällt auf regelbasiertes Scoring zurück bei fehlendem Modell."""
        engine = AIRankingEngine(model_path="/tmp/does_not_exist.json")
        assert engine.model is None
        assert engine._use_model is False


class TestRankSuggestions:
    """Tests für die rank_suggestions Methode."""

    def test_empty_list_returns_empty(
        self, engine: AIRankingEngine, sample_market_context: dict
    ):
        """Leere Eingabeliste ergibt leere Ausgabeliste."""
        result = engine.rank_suggestions([], sample_market_context)
        assert result == []

    def test_single_suggestion(
        self,
        engine: AIRankingEngine,
        sample_suggestion: TradeSuggestion,
        sample_market_context: dict,
    ):
        """Einzelne Suggestion wird korrekt bewertet."""
        result = engine.rank_suggestions([sample_suggestion], sample_market_context)
        assert len(result) == 1
        assert isinstance(result[0], RankedSuggestion)
        assert result[0].suggestion is sample_suggestion
        assert 0.0 <= result[0].ai_score <= 100.0
        assert len(result[0].reasoning) > 0

    def test_results_sorted_descending(
        self,
        engine: AIRankingEngine,
        multiple_suggestions: list[TradeSuggestion],
        sample_market_context: dict,
    ):
        """Ergebnisse sind absteigend nach ai_score sortiert."""
        result = engine.rank_suggestions(multiple_suggestions, sample_market_context)
        scores = [r.ai_score for r in result]
        assert scores == sorted(scores, reverse=True)

    def test_all_scores_in_range(
        self,
        engine: AIRankingEngine,
        multiple_suggestions: list[TradeSuggestion],
        sample_market_context: dict,
    ):
        """Alle Scores liegen im Bereich [0, 100]."""
        result = engine.rank_suggestions(multiple_suggestions, sample_market_context)
        for ranked in result:
            assert 0.0 <= ranked.ai_score <= 100.0

    def test_all_have_reasoning(
        self,
        engine: AIRankingEngine,
        multiple_suggestions: list[TradeSuggestion],
        sample_market_context: dict,
    ):
        """Alle RankedSuggestions haben eine nicht-leere Begründung."""
        result = engine.rank_suggestions(multiple_suggestions, sample_market_context)
        for ranked in result:
            assert isinstance(ranked.reasoning, str)
            assert len(ranked.reasoning) > 0

    def test_preserves_original_suggestions(
        self,
        engine: AIRankingEngine,
        multiple_suggestions: list[TradeSuggestion],
        sample_market_context: dict,
    ):
        """Originale TradeSuggestions bleiben unverändert erhalten."""
        result = engine.rank_suggestions(multiple_suggestions, sample_market_context)
        result_suggestions = [r.suggestion for r in result]
        for s in multiple_suggestions:
            assert s in result_suggestions


class TestExtractFeatures:
    """Tests für die _extract_features Methode."""

    def test_feature_vector_length(
        self,
        engine: AIRankingEngine,
        sample_suggestion: TradeSuggestion,
        sample_market_context: dict,
    ):
        """Feature-Vektor hat die korrekte Länge (8 Features)."""
        features = engine._extract_features(sample_suggestion, sample_market_context)
        assert len(features) == 8

    def test_feature_vector_dtype(
        self,
        engine: AIRankingEngine,
        sample_suggestion: TradeSuggestion,
        sample_market_context: dict,
    ):
        """Feature-Vektor hat den korrekten Datentyp."""
        features = engine._extract_features(sample_suggestion, sample_market_context)
        assert features.dtype == np.float64

    def test_iv_rank_feature(
        self,
        engine: AIRankingEngine,
        sample_suggestion: TradeSuggestion,
        sample_market_context: dict,
    ):
        """IV Rank wird korrekt als erstes Feature extrahiert."""
        features = engine._extract_features(sample_suggestion, sample_market_context)
        assert features[0] == sample_suggestion.iv_rank

    def test_delta_absolute_value(
        self,
        engine: AIRankingEngine,
        sample_suggestion: TradeSuggestion,
        sample_market_context: dict,
    ):
        """Delta wird als Absolutwert extrahiert."""
        features = engine._extract_features(sample_suggestion, sample_market_context)
        assert features[1] == abs(sample_suggestion.delta)

    def test_historical_volatility_extraction(
        self,
        engine: AIRankingEngine,
        sample_suggestion: TradeSuggestion,
        sample_market_context: dict,
    ):
        """Historische Volatilität wird korrekt aus dem Marktkontext extrahiert."""
        features = engine._extract_features(sample_suggestion, sample_market_context)
        expected_hv = sample_market_context["historical_volatility"]["AAPL"]
        assert features[5] == expected_hv

    def test_missing_hv_defaults_to_zero(
        self, engine: AIRankingEngine, sample_suggestion: TradeSuggestion
    ):
        """Fehlende HV-Daten werden mit 0.0 ersetzt."""
        context = {"market_regime": "neutral", "historical_volatility": {}}
        features = engine._extract_features(sample_suggestion, context)
        assert features[5] == 0.0

    def test_market_regime_encoding(
        self,
        engine: AIRankingEngine,
        sample_suggestion: TradeSuggestion,
    ):
        """Marktregime wird korrekt numerisch kodiert."""
        for regime, expected_value in MARKET_REGIME_MAP.items():
            context = {
                "market_regime": regime,
                "historical_volatility": {},
                "sector_performance": {},
            }
            features = engine._extract_features(sample_suggestion, context)
            assert features[7] == expected_value

    def test_sector_performance_average(
        self,
        engine: AIRankingEngine,
        sample_suggestion: TradeSuggestion,
        sample_market_context: dict,
    ):
        """Sektor-Performance wird als Durchschnitt berechnet."""
        features = engine._extract_features(sample_suggestion, sample_market_context)
        sector_perf = sample_market_context["sector_performance"]
        expected_avg = sum(sector_perf.values()) / len(sector_perf)
        assert abs(features[6] - expected_avg) < 1e-10


class TestGenerateReasoning:
    """Tests für die _generate_reasoning Methode."""

    def test_reasoning_not_empty(
        self, engine: AIRankingEngine, sample_suggestion: TradeSuggestion
    ):
        """Begründung ist nie leer."""
        importances = {name: 1.0 / len(FEATURE_NAMES) for name in FEATURE_NAMES}
        reasoning = engine._generate_reasoning(sample_suggestion, 75.0, importances)
        assert len(reasoning) > 0

    def test_reasoning_contains_score(
        self, engine: AIRankingEngine, sample_suggestion: TradeSuggestion
    ):
        """Begründung enthält den Score-Wert."""
        importances = {name: 1.0 / len(FEATURE_NAMES) for name in FEATURE_NAMES}
        reasoning = engine._generate_reasoning(sample_suggestion, 75.0, importances)
        assert "75" in reasoning

    def test_high_score_reasoning(
        self, engine: AIRankingEngine, sample_suggestion: TradeSuggestion
    ):
        """Hoher Score erzeugt positive Begründung."""
        importances = {"iv_rank": 0.5, "probability_of_profit": 0.3, "delta": 0.2}
        reasoning = engine._generate_reasoning(sample_suggestion, 85.0, importances)
        assert "Hervorragender Trade" in reasoning

    def test_low_score_reasoning(
        self, engine: AIRankingEngine, sample_suggestion: TradeSuggestion
    ):
        """Niedriger Score erzeugt entsprechende Begründung."""
        importances = {"iv_rank": 0.5, "probability_of_profit": 0.3, "delta": 0.2}
        reasoning = engine._generate_reasoning(sample_suggestion, 15.0, importances)
        assert "Schwacher Trade" in reasoning

    def test_reasoning_is_german(
        self, engine: AIRankingEngine, sample_suggestion: TradeSuggestion
    ):
        """Begründung ist auf Deutsch."""
        importances = {"iv_rank": 0.5, "probability_of_profit": 0.3, "delta": 0.2}
        reasoning = engine._generate_reasoning(sample_suggestion, 65.0, importances)
        # Prüfe auf deutsche Begriffe
        assert any(
            word in reasoning
            for word in ["Score", "Bewertung", "Trade", "IV Rank", "Delta", "DTE"]
        )


class TestRuleBasedScoring:
    """Tests für das regelbasierte Fallback-Scoring."""

    def test_ideal_suggestion_high_score(self, engine: AIRankingEngine):
        """Ideale Suggestion erhält hohen Score."""
        ideal = TradeSuggestion(
            underlying="AAPL",
            strike=190.0,
            expiration=date(2024, 3, 15),
            option_type="put",
            strategy_type="cash_secured_put",
            premium_bid=3.00,
            delta=-0.20,  # Ideal
            iv_rank=80.0,  # Hoch
            dte=32,  # Ideal
            probability_of_profit=0.85,  # Hoch
            expected_value=200.0,  # Positiv
            combined_score=85.0,
        )
        context = {
            "market_regime": "bullish",
            "historical_volatility": {"AAPL": 0.25},
            "sector_performance": {"Technology": 0.02},
        }
        result = engine.rank_suggestions([ideal], context)
        assert result[0].ai_score >= 60.0

    def test_poor_suggestion_low_score(self, engine: AIRankingEngine):
        """Schlechte Suggestion erhält niedrigen Score."""
        poor = TradeSuggestion(
            underlying="XYZ",
            strike=50.0,
            expiration=date(2024, 6, 21),
            option_type="put",
            strategy_type="cash_secured_put",
            premium_bid=0.10,
            delta=-0.50,  # Zu aggressiv
            iv_rank=10.0,  # Niedrig
            dte=90,  # Zu lang
            probability_of_profit=0.35,  # Niedrig
            expected_value=-200.0,  # Negativ
            combined_score=25.0,
        )
        context = {
            "market_regime": "bearish",
            "historical_volatility": {},
            "sector_performance": {},
        }
        result = engine.rank_suggestions([poor], context)
        assert result[0].ai_score < 50.0

    def test_score_always_bounded(self, engine: AIRankingEngine):
        """Score ist immer im Bereich [0, 100], auch bei extremen Werten."""
        extreme = TradeSuggestion(
            underlying="TEST",
            strike=1.0,
            expiration=date(2024, 3, 15),
            option_type="put",
            strategy_type="cash_secured_put",
            premium_bid=0.01,
            delta=-0.99,
            iv_rank=100.0,
            dte=1,
            probability_of_profit=1.0,
            expected_value=10000.0,
            combined_score=100.0,
        )
        context = {"market_regime": "neutral", "historical_volatility": {}, "sector_performance": {}}
        result = engine.rank_suggestions([extreme], context)
        assert 0.0 <= result[0].ai_score <= 100.0


class TestLoadModel:
    """Tests für die _load_model Methode."""

    def test_nonexistent_path_returns_none(self):
        """Nicht existierender Pfad gibt None zurück."""
        engine = AIRankingEngine(model_path="/tmp/nonexistent_model_xyz.json")
        assert engine.model is None

    def test_invalid_file_returns_none(self, tmp_path):
        """Ungültige Modelldatei gibt None zurück (Fallback)."""
        invalid_model = tmp_path / "invalid_model.json"
        invalid_model.write_text("this is not a valid model file")
        engine = AIRankingEngine(model_path=str(invalid_model))
        assert engine.model is None
        assert engine._use_model is False


class TestEdgeCases:
    """Tests für Randfälle."""

    def test_empty_market_context(self, engine: AIRankingEngine, sample_suggestion: TradeSuggestion):
        """Leerer Marktkontext führt nicht zu Fehlern."""
        result = engine.rank_suggestions([sample_suggestion], {})
        assert len(result) == 1
        assert 0.0 <= result[0].ai_score <= 100.0

    def test_unknown_market_regime(self, engine: AIRankingEngine, sample_suggestion: TradeSuggestion):
        """Unbekanntes Marktregime wird als neutral behandelt."""
        context = {
            "market_regime": "unknown_regime",
            "historical_volatility": {},
            "sector_performance": {},
        }
        features = engine._extract_features(sample_suggestion, context)
        # Unbekanntes Regime → Default 0.5 (neutral)
        assert features[7] == 0.5

    def test_suggestion_with_zero_values(self, engine: AIRankingEngine):
        """Suggestion mit Nullwerten wird korrekt verarbeitet."""
        zero_suggestion = TradeSuggestion(
            underlying="TEST",
            strike=100.0,
            expiration=date(2024, 3, 15),
            option_type="call",
            strategy_type="covered_call",
            premium_bid=0.0,
            delta=0.0,
            iv_rank=0.0,
            dte=0,
            probability_of_profit=0.0,
            expected_value=0.0,
            combined_score=0.0,
        )
        context = {"market_regime": "neutral", "historical_volatility": {}, "sector_performance": {}}
        result = engine.rank_suggestions([zero_suggestion], context)
        assert len(result) == 1
        assert 0.0 <= result[0].ai_score <= 100.0
        assert len(result[0].reasoning) > 0
