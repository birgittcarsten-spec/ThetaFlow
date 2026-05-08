"""Unit-Tests für die Volatility Engine.

Testet historische Volatilität, ATM-IV-Extraktion, IV Rank,
IV Percentile und Volatilitätsbewertung.
"""

import numpy as np
import pandas as pd
import pytest

from engines.volatility_engine import VolatilityEngine, VolatilityRating


@pytest.fixture
def engine():
    """Standard VolatilityEngine-Instanz."""
    return VolatilityEngine()


@pytest.fixture
def custom_engine():
    """VolatilityEngine mit benutzerdefinierten Schwellenwerten."""
    return VolatilityEngine(thresholds={"low": 20, "medium": 40, "high": 60})


@pytest.fixture
def sample_prices():
    """Beispiel-Preiszeitreihe (100 Tage, leicht steigend mit Volatilität)."""
    np.random.seed(42)
    # Simulate a stock price path with known characteristics
    returns = np.random.normal(0.0005, 0.015, 100)
    prices = 100.0 * np.cumprod(1 + returns)
    return pd.Series(prices)


@pytest.fixture
def constant_prices():
    """Konstante Preiszeitreihe (keine Volatilität)."""
    return pd.Series([100.0] * 50)


@pytest.fixture
def sample_option_chain():
    """Beispiel-Optionskette mit IV-Werten."""
    return pd.DataFrame(
        {
            "strike": [90.0, 95.0, 100.0, 105.0, 110.0],
            "iv": [0.35, 0.30, 0.25, 0.28, 0.32],
            "option_type": ["put", "put", "call", "call", "call"],
            "underlying_price": [100.0, 100.0, 100.0, 100.0, 100.0],
        }
    )


@pytest.fixture
def iv_history():
    """Beispiel IV-Historie über 252 Tage."""
    np.random.seed(123)
    # IV values ranging from 0.15 to 0.45
    return pd.Series(np.random.uniform(0.15, 0.45, 252))


class TestCalculateHistoricalVolatility:
    """Tests für calculate_historical_volatility()."""

    def test_basic_calculation(self, engine, sample_prices):
        """HV-Berechnung liefert positiven Wert."""
        hv = engine.calculate_historical_volatility(sample_prices, window=20)
        assert hv > 0
        assert np.isfinite(hv)

    def test_annualized_result(self, engine, sample_prices):
        """HV ist annualisiert (typisch zwischen 0.05 und 2.0 für Aktien)."""
        hv = engine.calculate_historical_volatility(sample_prices, window=20)
        # For typical stock data, annualized HV should be reasonable
        assert 0.01 < hv < 5.0

    def test_different_windows(self, engine, sample_prices):
        """HV-Berechnung funktioniert mit verschiedenen Fenstern."""
        hv_20 = engine.calculate_historical_volatility(sample_prices, window=20)
        hv_30 = engine.calculate_historical_volatility(sample_prices, window=30)
        hv_60 = engine.calculate_historical_volatility(sample_prices, window=60)

        # All should be positive and finite
        for hv in [hv_20, hv_30, hv_60]:
            assert hv > 0
            assert np.isfinite(hv)

    def test_constant_prices_zero_volatility(self, engine, constant_prices):
        """Konstante Preise ergeben Volatilität von 0."""
        hv = engine.calculate_historical_volatility(constant_prices, window=20)
        assert hv == 0.0

    def test_insufficient_data_raises(self, engine):
        """Zu wenig Datenpunkte löst ValueError aus."""
        short_prices = pd.Series([100.0, 101.0, 102.0])
        with pytest.raises(ValueError, match="Mindestens"):
            engine.calculate_historical_volatility(short_prices, window=20)

    def test_invalid_window_raises(self, engine, sample_prices):
        """Window <= 0 löst ValueError aus."""
        with pytest.raises(ValueError, match="Window muss positiv"):
            engine.calculate_historical_volatility(sample_prices, window=0)
        with pytest.raises(ValueError, match="Window muss positiv"):
            engine.calculate_historical_volatility(sample_prices, window=-5)

    def test_known_volatility(self, engine):
        """Bekannte Volatilität wird korrekt berechnet."""
        # Create prices with known daily returns std of ~0.01
        np.random.seed(99)
        daily_returns = np.random.normal(0, 0.01, 30)
        prices = 100.0 * np.cumprod(1 + daily_returns)
        prices = pd.Series(np.concatenate([[100.0], prices]))

        hv = engine.calculate_historical_volatility(prices, window=30)
        # Expected: ~0.01 * sqrt(252) ≈ 0.159
        assert 0.05 < hv < 0.30


class TestExtractImpliedVolatility:
    """Tests für extract_implied_volatility()."""

    def test_basic_extraction(self, engine, sample_option_chain):
        """ATM-IV wird korrekt extrahiert."""
        iv = engine.extract_implied_volatility(sample_option_chain)
        # ATM strike is 100, IV at strike 100 is 0.25
        assert iv == pytest.approx(0.25)

    def test_without_underlying_price(self, engine):
        """Ohne underlying_price wird Midpoint der Strikes verwendet."""
        chain = pd.DataFrame(
            {
                "strike": [90.0, 100.0, 110.0],
                "iv": [0.30, 0.25, 0.28],
                "option_type": ["put", "call", "call"],
            }
        )
        iv = engine.extract_implied_volatility(chain)
        # Midpoint of strikes: (90+110)/2 = 100, closest strike is 100
        assert iv == pytest.approx(0.25)

    def test_empty_chain_raises(self, engine):
        """Leere Option Chain löst ValueError aus."""
        empty_chain = pd.DataFrame(columns=["strike", "iv", "option_type"])
        with pytest.raises(ValueError, match="leer"):
            engine.extract_implied_volatility(empty_chain)

    def test_no_valid_iv_raises(self, engine):
        """Keine gültigen IV-Werte löst ValueError aus."""
        chain = pd.DataFrame(
            {
                "strike": [100.0, 105.0],
                "iv": [np.nan, 0.0],
                "option_type": ["call", "call"],
            }
        )
        with pytest.raises(ValueError, match="Keine gültigen IV-Werte"):
            engine.extract_implied_volatility(chain)

    def test_missing_columns_raises(self, engine):
        """Fehlende Spalten lösen ValueError aus."""
        chain = pd.DataFrame({"strike": [100.0], "price": [5.0]})
        with pytest.raises(ValueError, match="Spalten"):
            engine.extract_implied_volatility(chain)

    def test_spot_column_used(self, engine):
        """'spot' Spalte wird als Referenzkurs verwendet."""
        chain = pd.DataFrame(
            {
                "strike": [95.0, 100.0, 105.0],
                "iv": [0.30, 0.25, 0.20],
                "option_type": ["put", "call", "call"],
                "spot": [97.0, 97.0, 97.0],
            }
        )
        iv = engine.extract_implied_volatility(chain)
        # Spot is 97, closest strike is 95
        assert iv == pytest.approx(0.30)


class TestCalculateIVRank:
    """Tests für calculate_iv_rank()."""

    def test_basic_calculation(self, engine, iv_history):
        """IV Rank wird korrekt berechnet."""
        current_iv = 0.30
        rank = engine.calculate_iv_rank(current_iv, iv_history)
        assert 0 <= rank <= 100

    def test_at_minimum(self, engine):
        """IV am Minimum ergibt Rank 0."""
        history = pd.Series([0.20, 0.25, 0.30, 0.35, 0.40])
        rank = engine.calculate_iv_rank(0.20, history)
        assert rank == pytest.approx(0.0)

    def test_at_maximum(self, engine):
        """IV am Maximum ergibt Rank 100."""
        history = pd.Series([0.20, 0.25, 0.30, 0.35, 0.40])
        rank = engine.calculate_iv_rank(0.40, history)
        assert rank == pytest.approx(100.0)

    def test_at_midpoint(self, engine):
        """IV in der Mitte ergibt Rank 50."""
        history = pd.Series([0.20, 0.25, 0.30, 0.35, 0.40])
        rank = engine.calculate_iv_rank(0.30, history)
        assert rank == pytest.approx(50.0)

    def test_formula_correctness(self, engine):
        """Formel: (current - min) / (max - min) * 100."""
        history = pd.Series([0.10, 0.20, 0.30, 0.40, 0.50])
        current_iv = 0.35
        expected = (0.35 - 0.10) / (0.50 - 0.10) * 100  # 62.5
        rank = engine.calculate_iv_rank(current_iv, history)
        assert rank == pytest.approx(expected)

    def test_constant_history_returns_50(self, engine):
        """Konstante IV-Historie ergibt Rank 50 (neutral)."""
        history = pd.Series([0.25] * 252)
        rank = engine.calculate_iv_rank(0.25, history)
        assert rank == pytest.approx(50.0)

    def test_clamped_above_max(self, engine):
        """IV über dem Maximum wird auf 100 begrenzt."""
        history = pd.Series([0.20, 0.25, 0.30])
        rank = engine.calculate_iv_rank(0.50, history)
        assert rank == pytest.approx(100.0)

    def test_clamped_below_min(self, engine):
        """IV unter dem Minimum wird auf 0 begrenzt."""
        history = pd.Series([0.20, 0.25, 0.30])
        rank = engine.calculate_iv_rank(0.10, history)
        assert rank == pytest.approx(0.0)

    def test_empty_history_raises(self, engine):
        """Leere Historie löst ValueError aus."""
        with pytest.raises(ValueError, match="nicht leer"):
            engine.calculate_iv_rank(0.25, pd.Series(dtype=float))


class TestCalculateIVPercentile:
    """Tests für calculate_iv_percentile()."""

    def test_basic_calculation(self, engine, iv_history):
        """IV Percentile wird korrekt berechnet."""
        current_iv = 0.30
        percentile = engine.calculate_iv_percentile(current_iv, iv_history)
        assert 0 <= percentile <= 100

    def test_all_below(self, engine):
        """Wenn alle historischen Werte niedriger sind, Percentile = 100."""
        history = pd.Series([0.10, 0.15, 0.20, 0.25])
        percentile = engine.calculate_iv_percentile(0.30, history)
        assert percentile == pytest.approx(100.0)

    def test_all_above(self, engine):
        """Wenn alle historischen Werte höher sind, Percentile = 0."""
        history = pd.Series([0.30, 0.35, 0.40, 0.45])
        percentile = engine.calculate_iv_percentile(0.25, history)
        assert percentile == pytest.approx(0.0)

    def test_half_below(self, engine):
        """Wenn die Hälfte niedriger ist, Percentile = 50."""
        history = pd.Series([0.10, 0.20, 0.30, 0.40])
        percentile = engine.calculate_iv_percentile(0.25, history)
        # 2 out of 4 are below 0.25
        assert percentile == pytest.approx(50.0)

    def test_formula_correctness(self, engine):
        """Formel: (days with IV < current) / total_days * 100."""
        history = pd.Series([0.10, 0.15, 0.20, 0.25, 0.30])
        current_iv = 0.22
        # 3 values below 0.22: 0.10, 0.15, 0.20
        expected = (3 / 5) * 100  # 60.0
        percentile = engine.calculate_iv_percentile(current_iv, history)
        assert percentile == pytest.approx(expected)

    def test_empty_history_raises(self, engine):
        """Leere Historie löst ValueError aus."""
        with pytest.raises(ValueError, match="nicht leer"):
            engine.calculate_iv_percentile(0.25, pd.Series(dtype=float))


class TestRateVolatility:
    """Tests für rate_volatility()."""

    def test_low_rating(self, engine):
        """IV Rank 0-25 ergibt 'niedrig'."""
        assert engine.rate_volatility(0.0) == VolatilityRating.LOW
        assert engine.rate_volatility(10.0) == VolatilityRating.LOW
        assert engine.rate_volatility(24.9) == VolatilityRating.LOW

    def test_medium_rating(self, engine):
        """IV Rank 25-50 ergibt 'mittel'."""
        assert engine.rate_volatility(25.0) == VolatilityRating.MEDIUM
        assert engine.rate_volatility(37.5) == VolatilityRating.MEDIUM
        assert engine.rate_volatility(49.9) == VolatilityRating.MEDIUM

    def test_high_rating(self, engine):
        """IV Rank 50-75 ergibt 'hoch'."""
        assert engine.rate_volatility(50.0) == VolatilityRating.HIGH
        assert engine.rate_volatility(62.5) == VolatilityRating.HIGH
        assert engine.rate_volatility(74.9) == VolatilityRating.HIGH

    def test_very_high_rating(self, engine):
        """IV Rank 75-100 ergibt 'sehr hoch'."""
        assert engine.rate_volatility(75.0) == VolatilityRating.VERY_HIGH
        assert engine.rate_volatility(87.5) == VolatilityRating.VERY_HIGH
        assert engine.rate_volatility(100.0) == VolatilityRating.VERY_HIGH

    def test_custom_thresholds(self, custom_engine):
        """Benutzerdefinierte Schwellenwerte werden korrekt angewendet."""
        # Custom: low=20, medium=40, high=60
        assert custom_engine.rate_volatility(15.0) == VolatilityRating.LOW
        assert custom_engine.rate_volatility(30.0) == VolatilityRating.MEDIUM
        assert custom_engine.rate_volatility(50.0) == VolatilityRating.HIGH
        assert custom_engine.rate_volatility(70.0) == VolatilityRating.VERY_HIGH

    def test_boundary_values(self, engine):
        """Grenzwerte werden korrekt zugeordnet."""
        # At exact boundary, the value belongs to the higher category
        assert engine.rate_volatility(25.0) == VolatilityRating.MEDIUM
        assert engine.rate_volatility(50.0) == VolatilityRating.HIGH
        assert engine.rate_volatility(75.0) == VolatilityRating.VERY_HIGH

    def test_enum_values(self):
        """Enum-Werte sind korrekt definiert."""
        assert VolatilityRating.LOW.value == "niedrig"
        assert VolatilityRating.MEDIUM.value == "mittel"
        assert VolatilityRating.HIGH.value == "hoch"
        assert VolatilityRating.VERY_HIGH.value == "sehr hoch"

    def test_enum_is_string(self):
        """VolatilityRating ist ein String-Enum."""
        assert isinstance(VolatilityRating.LOW, str)
        assert VolatilityRating.LOW == "niedrig"
