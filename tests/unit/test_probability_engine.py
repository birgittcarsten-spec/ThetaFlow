"""Unit-Tests für die Probability Engine.

Testet die Wahrscheinlichkeitsberechnung für Optionsstrategien:
- Probability of Profit (Short Put, Short Call)
- Expected Value
- Probability OTM
- Eingabevalidierung und Fehlerbehandlung
"""

import math

import pytest

from engines.probability_engine import ProbabilityEngine, ProbabilityResult


@pytest.fixture
def engine():
    """ProbabilityEngine mit Standard-Zinssatz."""
    return ProbabilityEngine(risk_free_rate=0.05)


class TestProbabilityResult:
    """Tests für die ProbabilityResult Dataclass."""

    def test_create_probability_result(self):
        result = ProbabilityResult(
            probability_of_profit=0.72,
            expected_value=15.50,
            probability_otm=0.68,
        )
        assert result.probability_of_profit == 0.72
        assert result.expected_value == 15.50
        assert result.probability_otm == 0.68


class TestCalculateProbabilityOfProfit:
    """Tests für calculate_probability_of_profit()."""

    def test_short_put_otm_high_probability(self, engine):
        """Short Put weit OTM sollte hohe Gewinnwahrscheinlichkeit haben."""
        # SPY at 450, selling 400 put, 30 DTE, 20% IV, $2 premium
        prob = engine.calculate_probability_of_profit(
            spot=450.0, strike=400.0, dte=30, iv=0.20, option_type="put", premium=2.0
        )
        assert 0.0 <= prob <= 1.0
        assert prob > 0.8  # Far OTM put should have high PoP

    def test_short_put_atm_around_50_percent(self, engine):
        """Short Put ATM sollte nahe 50% Gewinnwahrscheinlichkeit haben (plus premium)."""
        # ATM put with some premium shifts breakeven lower
        prob = engine.calculate_probability_of_profit(
            spot=100.0, strike=100.0, dte=30, iv=0.30, option_type="put", premium=3.0
        )
        assert 0.0 <= prob <= 1.0
        assert prob > 0.50  # Premium shifts breakeven, so > 50%

    def test_short_call_otm_high_probability(self, engine):
        """Short Call weit OTM sollte hohe Gewinnwahrscheinlichkeit haben."""
        # SPY at 450, selling 500 call, 30 DTE, 20% IV, $1 premium
        prob = engine.calculate_probability_of_profit(
            spot=450.0, strike=500.0, dte=30, iv=0.20, option_type="call", premium=1.0
        )
        assert 0.0 <= prob <= 1.0
        assert prob > 0.8  # Far OTM call should have high PoP

    def test_short_call_atm(self, engine):
        """Short Call ATM mit Prämie sollte > 50% haben."""
        prob = engine.calculate_probability_of_profit(
            spot=100.0, strike=100.0, dte=30, iv=0.30, option_type="call", premium=4.0
        )
        assert 0.0 <= prob <= 1.0
        assert prob > 0.50

    def test_result_rounded_to_2_decimals(self, engine):
        """Ergebnis sollte auf 2 Dezimalstellen gerundet sein."""
        prob = engine.calculate_probability_of_profit(
            spot=150.0, strike=140.0, dte=45, iv=0.25, option_type="put", premium=1.5
        )
        # Check that it's rounded to 2 decimal places
        assert prob == round(prob, 2)

    def test_result_in_valid_range(self, engine):
        """Ergebnis muss im Bereich [0.00, 1.00] liegen."""
        prob = engine.calculate_probability_of_profit(
            spot=200.0, strike=180.0, dte=20, iv=0.35, option_type="put", premium=2.0
        )
        assert 0.0 <= prob <= 1.0

    def test_higher_premium_increases_pop(self, engine):
        """Höhere Prämie sollte die Gewinnwahrscheinlichkeit erhöhen."""
        prob_low = engine.calculate_probability_of_profit(
            spot=100.0, strike=95.0, dte=30, iv=0.25, option_type="put", premium=1.0
        )
        prob_high = engine.calculate_probability_of_profit(
            spot=100.0, strike=95.0, dte=30, iv=0.25, option_type="put", premium=5.0
        )
        assert prob_high >= prob_low

    def test_put_breakeven_at_zero_returns_1(self, engine):
        """Wenn Breakeven <= 0 (Strike - Premium <= 0), immer profitabel."""
        prob = engine.calculate_probability_of_profit(
            spot=10.0, strike=5.0, dte=30, iv=0.50, option_type="put", premium=6.0
        )
        assert prob == 1.0

    def test_invalid_spot_returns_nan(self, engine):
        """Ungültiger Spot-Preis sollte NaN zurückgeben."""
        prob = engine.calculate_probability_of_profit(
            spot=-10.0, strike=100.0, dte=30, iv=0.25, option_type="put", premium=2.0
        )
        assert math.isnan(prob)

    def test_invalid_dte_returns_nan(self, engine):
        """Ungültige DTE sollte NaN zurückgeben."""
        prob = engine.calculate_probability_of_profit(
            spot=100.0, strike=95.0, dte=0, iv=0.25, option_type="put", premium=2.0
        )
        assert math.isnan(prob)

    def test_invalid_iv_returns_nan(self, engine):
        """Ungültige IV sollte NaN zurückgeben."""
        prob = engine.calculate_probability_of_profit(
            spot=100.0, strike=95.0, dte=30, iv=-0.1, option_type="put", premium=2.0
        )
        assert math.isnan(prob)

    def test_invalid_option_type_returns_nan(self, engine):
        """Ungültiger Optionstyp sollte NaN zurückgeben."""
        prob = engine.calculate_probability_of_profit(
            spot=100.0, strike=95.0, dte=30, iv=0.25, option_type="invalid", premium=2.0
        )
        assert math.isnan(prob)

    def test_negative_premium_returns_nan(self, engine):
        """Negative Prämie sollte NaN zurückgeben."""
        prob = engine.calculate_probability_of_profit(
            spot=100.0, strike=95.0, dte=30, iv=0.25, option_type="put", premium=-1.0
        )
        assert math.isnan(prob)

    def test_case_insensitive_option_type(self, engine):
        """Optionstyp sollte case-insensitive sein."""
        prob_lower = engine.calculate_probability_of_profit(
            spot=100.0, strike=95.0, dte=30, iv=0.25, option_type="put", premium=2.0
        )
        prob_upper = engine.calculate_probability_of_profit(
            spot=100.0, strike=95.0, dte=30, iv=0.25, option_type="Put", premium=2.0
        )
        assert prob_lower == prob_upper


class TestCalculateExpectedValue:
    """Tests für calculate_expected_value()."""

    def test_positive_ev(self, engine):
        """Hohe Gewinnwahrscheinlichkeit mit guter Prämie ergibt positiven EV."""
        ev = engine.calculate_expected_value(
            probability_of_profit=0.80, premium=100.0, max_loss=200.0
        )
        # EV = 0.80 * 100 - 0.20 * 200 = 80 - 40 = 40
        assert ev == 40.0

    def test_negative_ev(self, engine):
        """Niedrige Gewinnwahrscheinlichkeit mit hohem Verlust ergibt negativen EV."""
        ev = engine.calculate_expected_value(
            probability_of_profit=0.30, premium=50.0, max_loss=300.0
        )
        # EV = 0.30 * 50 - 0.70 * 300 = 15 - 210 = -195
        assert ev == -195.0

    def test_zero_ev(self, engine):
        """Breakeven-Szenario ergibt EV = 0."""
        # EV = p * premium - (1-p) * max_loss = 0
        # 0.75 * 100 - 0.25 * 300 = 75 - 75 = 0
        ev = engine.calculate_expected_value(
            probability_of_profit=0.75, premium=100.0, max_loss=300.0
        )
        assert ev == 0.0

    def test_result_rounded_to_2_decimals(self, engine):
        """Ergebnis sollte auf 2 Dezimalstellen gerundet sein."""
        ev = engine.calculate_expected_value(
            probability_of_profit=0.73, premium=55.0, max_loss=150.0
        )
        assert ev == round(ev, 2)

    def test_probability_1_returns_full_premium(self, engine):
        """Bei 100% Gewinnwahrscheinlichkeit ist EV = Premium."""
        ev = engine.calculate_expected_value(
            probability_of_profit=1.0, premium=100.0, max_loss=500.0
        )
        assert ev == 100.0

    def test_probability_0_returns_negative_max_loss(self, engine):
        """Bei 0% Gewinnwahrscheinlichkeit ist EV = -Max Loss."""
        ev = engine.calculate_expected_value(
            probability_of_profit=0.0, premium=100.0, max_loss=500.0
        )
        assert ev == -500.0

    def test_invalid_probability_above_1_returns_nan(self, engine):
        """Wahrscheinlichkeit > 1 sollte NaN zurückgeben."""
        ev = engine.calculate_expected_value(
            probability_of_profit=1.5, premium=100.0, max_loss=200.0
        )
        assert math.isnan(ev)

    def test_invalid_probability_below_0_returns_nan(self, engine):
        """Wahrscheinlichkeit < 0 sollte NaN zurückgeben."""
        ev = engine.calculate_expected_value(
            probability_of_profit=-0.1, premium=100.0, max_loss=200.0
        )
        assert math.isnan(ev)

    def test_negative_premium_returns_nan(self, engine):
        """Negative Prämie sollte NaN zurückgeben."""
        ev = engine.calculate_expected_value(
            probability_of_profit=0.70, premium=-50.0, max_loss=200.0
        )
        assert math.isnan(ev)

    def test_negative_max_loss_returns_nan(self, engine):
        """Negativer Max Loss sollte NaN zurückgeben."""
        ev = engine.calculate_expected_value(
            probability_of_profit=0.70, premium=100.0, max_loss=-200.0
        )
        assert math.isnan(ev)

    def test_nan_probability_returns_nan(self, engine):
        """NaN Wahrscheinlichkeit sollte NaN zurückgeben."""
        ev = engine.calculate_expected_value(
            probability_of_profit=float("nan"), premium=100.0, max_loss=200.0
        )
        assert math.isnan(ev)


class TestCalculateProbabilityOTM:
    """Tests für calculate_probability_otm()."""

    def test_put_far_otm(self, engine):
        """Put weit OTM sollte hohe OTM-Wahrscheinlichkeit haben."""
        # SPY at 450, put at 400 strike
        prob = engine.calculate_probability_otm(
            spot=450.0, strike=400.0, dte=30, iv=0.20, option_type="put"
        )
        assert 0.0 <= prob <= 1.0
        assert prob > 0.8

    def test_call_far_otm(self, engine):
        """Call weit OTM sollte hohe OTM-Wahrscheinlichkeit haben."""
        # SPY at 450, call at 500 strike
        prob = engine.calculate_probability_otm(
            spot=450.0, strike=500.0, dte=30, iv=0.20, option_type="call"
        )
        assert 0.0 <= prob <= 1.0
        assert prob > 0.8

    def test_put_atm_around_50_percent(self, engine):
        """Put ATM sollte nahe 50% OTM-Wahrscheinlichkeit haben."""
        prob = engine.calculate_probability_otm(
            spot=100.0, strike=100.0, dte=30, iv=0.30, option_type="put"
        )
        assert 0.0 <= prob <= 1.0
        # ATM should be roughly around 50% (slightly above due to drift)
        assert 0.40 <= prob <= 0.60

    def test_call_atm_around_50_percent(self, engine):
        """Call ATM sollte nahe 50% OTM-Wahrscheinlichkeit haben."""
        prob = engine.calculate_probability_otm(
            spot=100.0, strike=100.0, dte=30, iv=0.30, option_type="call"
        )
        assert 0.0 <= prob <= 1.0
        assert 0.40 <= prob <= 0.60

    def test_put_deep_itm_low_probability(self, engine):
        """Put tief ITM sollte niedrige OTM-Wahrscheinlichkeit haben."""
        # Spot at 100, put at 150 strike (deep ITM)
        prob = engine.calculate_probability_otm(
            spot=100.0, strike=150.0, dte=30, iv=0.20, option_type="put"
        )
        assert prob < 0.2

    def test_call_deep_itm_low_probability(self, engine):
        """Call tief ITM sollte niedrige OTM-Wahrscheinlichkeit haben."""
        # Spot at 100, call at 50 strike (deep ITM)
        prob = engine.calculate_probability_otm(
            spot=100.0, strike=50.0, dte=30, iv=0.20, option_type="call"
        )
        assert prob < 0.2

    def test_result_rounded_to_2_decimals(self, engine):
        """Ergebnis sollte auf 2 Dezimalstellen gerundet sein."""
        prob = engine.calculate_probability_otm(
            spot=150.0, strike=140.0, dte=45, iv=0.25, option_type="put"
        )
        assert prob == round(prob, 2)

    def test_higher_iv_decreases_otm_probability_for_otm_put(self, engine):
        """Höhere IV sollte die OTM-Wahrscheinlichkeit für OTM-Optionen verringern."""
        prob_low_iv = engine.calculate_probability_otm(
            spot=100.0, strike=80.0, dte=30, iv=0.15, option_type="put"
        )
        prob_high_iv = engine.calculate_probability_otm(
            spot=100.0, strike=80.0, dte=30, iv=0.50, option_type="put"
        )
        # Higher IV means more uncertainty, so OTM probability decreases for far OTM
        assert prob_low_iv >= prob_high_iv

    def test_invalid_spot_returns_nan(self, engine):
        """Ungültiger Spot-Preis sollte NaN zurückgeben."""
        prob = engine.calculate_probability_otm(
            spot=0.0, strike=100.0, dte=30, iv=0.25, option_type="put"
        )
        assert math.isnan(prob)

    def test_invalid_option_type_returns_nan(self, engine):
        """Ungültiger Optionstyp sollte NaN zurückgeben."""
        prob = engine.calculate_probability_otm(
            spot=100.0, strike=95.0, dte=30, iv=0.25, option_type="straddle"
        )
        assert math.isnan(prob)


class TestProbabilityOTMvsPOP:
    """Tests für die Beziehung zwischen OTM-Wahrscheinlichkeit und PoP."""

    def test_pop_greater_than_otm_for_put(self, engine):
        """PoP sollte >= OTM-Wahrscheinlichkeit sein (Prämie verschiebt Breakeven)."""
        prob_otm = engine.calculate_probability_otm(
            spot=100.0, strike=95.0, dte=30, iv=0.25, option_type="put"
        )
        prob_pop = engine.calculate_probability_of_profit(
            spot=100.0, strike=95.0, dte=30, iv=0.25, option_type="put", premium=2.0
        )
        assert prob_pop >= prob_otm

    def test_pop_greater_than_otm_for_call(self, engine):
        """PoP sollte >= OTM-Wahrscheinlichkeit sein (Prämie verschiebt Breakeven)."""
        prob_otm = engine.calculate_probability_otm(
            spot=100.0, strike=105.0, dte=30, iv=0.25, option_type="call"
        )
        prob_pop = engine.calculate_probability_of_profit(
            spot=100.0, strike=105.0, dte=30, iv=0.25, option_type="call", premium=2.0
        )
        assert prob_pop >= prob_otm

    def test_pop_equals_otm_when_premium_zero(self, engine):
        """PoP sollte = OTM-Wahrscheinlichkeit sein wenn Prämie = 0."""
        prob_otm = engine.calculate_probability_otm(
            spot=100.0, strike=95.0, dte=30, iv=0.25, option_type="put"
        )
        prob_pop = engine.calculate_probability_of_profit(
            spot=100.0, strike=95.0, dte=30, iv=0.25, option_type="put", premium=0.0
        )
        assert prob_pop == prob_otm


class TestCustomRiskFreeRate:
    """Tests für verschiedene risikofreie Zinssätze."""

    def test_zero_risk_free_rate(self):
        """Engine mit Zinssatz 0 sollte funktionieren."""
        engine = ProbabilityEngine(risk_free_rate=0.0)
        prob = engine.calculate_probability_otm(
            spot=100.0, strike=95.0, dte=30, iv=0.25, option_type="put"
        )
        assert 0.0 <= prob <= 1.0

    def test_different_risk_free_rates(self):
        """Verschiedene Zinssätze sollten unterschiedliche Ergebnisse liefern."""
        engine_low = ProbabilityEngine(risk_free_rate=0.01)
        engine_high = ProbabilityEngine(risk_free_rate=0.10)

        prob_low = engine_low.calculate_probability_otm(
            spot=100.0, strike=95.0, dte=90, iv=0.25, option_type="put"
        )
        prob_high = engine_high.calculate_probability_otm(
            spot=100.0, strike=95.0, dte=90, iv=0.25, option_type="put"
        )
        # Higher risk-free rate increases expected drift, so put OTM probability increases
        assert prob_high > prob_low
