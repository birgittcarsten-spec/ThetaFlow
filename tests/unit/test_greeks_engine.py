"""Unit-Tests für die Greeks Engine.

Testet die Black-Scholes Greeks-Berechnung mit bekannten Referenzwerten,
Put-Call-Parity-Konsistenz und Grenzfälle.
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from engines.greeks_engine import GreeksEngine, GreeksResult


@pytest.fixture
def engine():
    """Standard GreeksEngine mit 5% risikofreiem Zinssatz."""
    return GreeksEngine(risk_free_rate=0.05)


class TestGreeksResult:
    """Tests für die GreeksResult Dataclass."""

    def test_greeks_result_creation(self):
        result = GreeksResult(delta=0.5, gamma=0.02, theta=-0.05, vega=0.15, rho=0.10)
        assert result.delta == 0.5
        assert result.gamma == 0.02
        assert result.theta == -0.05
        assert result.vega == 0.15
        assert result.rho == 0.10


class TestCalculateGreeks:
    """Tests für calculate_greeks() mit bekannten Black-Scholes-Referenzwerten."""

    def test_atm_call_delta_near_05(self, engine):
        """ATM Call sollte Delta nahe 0.5 haben."""
        result = engine.calculate_greeks(
            spot=100.0, strike=100.0, dte=30, iv=0.20, option_type="call"
        )
        # ATM Call Delta is slightly above 0.5 due to drift
        assert 0.45 < result.delta < 0.60

    def test_atm_put_delta_near_minus_05(self, engine):
        """ATM Put sollte Delta nahe -0.5 haben."""
        result = engine.calculate_greeks(
            spot=100.0, strike=100.0, dte=30, iv=0.20, option_type="put"
        )
        assert -0.60 < result.delta < -0.40

    def test_deep_itm_call_delta_near_1(self, engine):
        """Deep ITM Call sollte Delta nahe 1.0 haben."""
        result = engine.calculate_greeks(
            spot=150.0, strike=100.0, dte=30, iv=0.20, option_type="call"
        )
        assert result.delta > 0.95

    def test_deep_otm_call_delta_near_0(self, engine):
        """Deep OTM Call sollte Delta nahe 0.0 haben."""
        result = engine.calculate_greeks(
            spot=50.0, strike=100.0, dte=30, iv=0.20, option_type="call"
        )
        assert result.delta < 0.05

    def test_deep_itm_put_delta_near_minus_1(self, engine):
        """Deep ITM Put sollte Delta nahe -1.0 haben."""
        result = engine.calculate_greeks(
            spot=50.0, strike=100.0, dte=30, iv=0.20, option_type="put"
        )
        assert result.delta < -0.95

    def test_gamma_positive(self, engine):
        """Gamma sollte immer positiv sein."""
        result = engine.calculate_greeks(
            spot=100.0, strike=100.0, dte=30, iv=0.25, option_type="call"
        )
        assert result.gamma > 0

    def test_gamma_same_for_call_and_put(self, engine):
        """Gamma ist identisch für Call und Put mit gleichen Parametern."""
        call = engine.calculate_greeks(
            spot=100.0, strike=100.0, dte=30, iv=0.25, option_type="call"
        )
        put = engine.calculate_greeks(
            spot=100.0, strike=100.0, dte=30, iv=0.25, option_type="put"
        )
        assert abs(call.gamma - put.gamma) < 1e-10

    def test_theta_negative_for_long_options(self, engine):
        """Theta sollte für typische Optionen negativ sein (Zeitwertverfall)."""
        result = engine.calculate_greeks(
            spot=100.0, strike=100.0, dte=30, iv=0.25, option_type="call"
        )
        assert result.theta < 0

    def test_vega_positive(self, engine):
        """Vega sollte immer positiv sein."""
        result = engine.calculate_greeks(
            spot=100.0, strike=100.0, dte=30, iv=0.25, option_type="call"
        )
        assert result.vega > 0

    def test_vega_same_for_call_and_put(self, engine):
        """Vega ist identisch für Call und Put mit gleichen Parametern."""
        call = engine.calculate_greeks(
            spot=100.0, strike=100.0, dte=30, iv=0.25, option_type="call"
        )
        put = engine.calculate_greeks(
            spot=100.0, strike=100.0, dte=30, iv=0.25, option_type="put"
        )
        assert abs(call.vega - put.vega) < 1e-10

    def test_call_rho_positive(self, engine):
        """Call Rho sollte positiv sein."""
        result = engine.calculate_greeks(
            spot=100.0, strike=100.0, dte=30, iv=0.25, option_type="call"
        )
        assert result.rho > 0

    def test_put_rho_negative(self, engine):
        """Put Rho sollte negativ sein."""
        result = engine.calculate_greeks(
            spot=100.0, strike=100.0, dte=30, iv=0.25, option_type="put"
        )
        assert result.rho < 0

    def test_put_call_delta_parity(self, engine):
        """Put-Call-Parity: Call Delta - Put Delta = 1."""
        call = engine.calculate_greeks(
            spot=100.0, strike=100.0, dte=30, iv=0.25, option_type="call"
        )
        put = engine.calculate_greeks(
            spot=100.0, strike=100.0, dte=30, iv=0.25, option_type="put"
        )
        assert abs((call.delta - put.delta) - 1.0) < 1e-10

    def test_custom_risk_free_rate(self):
        """Benutzerdefinierter risikofreier Zinssatz wird verwendet."""
        engine = GreeksEngine(risk_free_rate=0.03)
        result_default = engine.calculate_greeks(
            spot=100.0, strike=100.0, dte=30, iv=0.25, option_type="call"
        )
        result_override = engine.calculate_greeks(
            spot=100.0, strike=100.0, dte=30, iv=0.25, option_type="call",
            risk_free_rate=0.08,
        )
        # Different rates should produce different results
        assert result_default.delta != result_override.delta

    def test_known_reference_values(self, engine):
        """Test mit bekannten Black-Scholes-Referenzwerten.

        S=100, K=100, T=1 year (365 days), r=0.05, sigma=0.20
        Expected (from standard BS tables):
        - Call Delta ≈ 0.6368
        - Gamma ≈ 0.0188
        """
        result = engine.calculate_greeks(
            spot=100.0, strike=100.0, dte=365, iv=0.20, option_type="call"
        )
        # d1 = (ln(1) + (0.05 + 0.02)*1) / (0.20*1) = 0.35
        # N(0.35) ≈ 0.6368
        assert abs(result.delta - 0.6368) < 0.01
        # Gamma = N'(0.35) / (100 * 0.20 * 1) = 0.3752 / 20 ≈ 0.01876
        assert abs(result.gamma - 0.01876) < 0.001

    def test_high_iv(self, engine):
        """Test mit sehr hoher impliziter Volatilität."""
        result = engine.calculate_greeks(
            spot=100.0, strike=100.0, dte=30, iv=3.0, option_type="call"
        )
        assert math.isfinite(result.delta)
        assert math.isfinite(result.gamma)
        assert math.isfinite(result.theta)
        assert math.isfinite(result.vega)
        assert math.isfinite(result.rho)

    def test_short_dte(self, engine):
        """Test mit kurzer Restlaufzeit (1 Tag)."""
        result = engine.calculate_greeks(
            spot=100.0, strike=100.0, dte=1, iv=0.25, option_type="call"
        )
        assert math.isfinite(result.delta)
        assert math.isfinite(result.gamma)
        assert math.isfinite(result.theta)
        assert math.isfinite(result.vega)
        assert math.isfinite(result.rho)


class TestValidation:
    """Tests für Eingabevalidierung."""

    def test_invalid_spot_raises(self, engine):
        with pytest.raises(ValueError, match="spot"):
            engine.calculate_greeks(
                spot=-10.0, strike=100.0, dte=30, iv=0.25, option_type="call"
            )

    def test_invalid_strike_raises(self, engine):
        with pytest.raises(ValueError, match="strike"):
            engine.calculate_greeks(
                spot=100.0, strike=0.0, dte=30, iv=0.25, option_type="call"
            )

    def test_invalid_dte_raises(self, engine):
        with pytest.raises(ValueError, match="dte"):
            engine.calculate_greeks(
                spot=100.0, strike=100.0, dte=0, iv=0.25, option_type="call"
            )

    def test_invalid_iv_raises(self, engine):
        with pytest.raises(ValueError, match="iv"):
            engine.calculate_greeks(
                spot=100.0, strike=100.0, dte=30, iv=-0.1, option_type="call"
            )

    def test_invalid_option_type_raises(self, engine):
        with pytest.raises(ValueError, match="option_type"):
            engine.calculate_greeks(
                spot=100.0, strike=100.0, dte=30, iv=0.25, option_type="straddle"
            )


class TestD1D2:
    """Tests für die statischen Hilfsmethoden _d1 und _d2."""

    def test_d1_atm_one_year(self):
        """d1 für ATM Option mit 1 Jahr Laufzeit."""
        # S=K=100, T=1, r=0.05, sigma=0.20
        # d1 = (ln(1) + (0.05 + 0.02)*1) / (0.20*1) = 0.07/0.20 = 0.35
        d1 = GreeksEngine._d1(100.0, 100.0, 1.0, 0.05, 0.20)
        assert abs(d1 - 0.35) < 1e-10

    def test_d2_from_d1(self):
        """d2 = d1 - sigma * sqrt(T)."""
        d1 = 0.35
        sigma = 0.20
        t = 1.0
        d2 = GreeksEngine._d2(d1, sigma, t)
        expected = 0.35 - 0.20 * 1.0  # = 0.15
        assert abs(d2 - expected) < 1e-10

    def test_d1_itm(self):
        """d1 für ITM Option (S > K)."""
        d1 = GreeksEngine._d1(150.0, 100.0, 1.0, 0.05, 0.20)
        # ln(1.5) + 0.07 / 0.20 = (0.4055 + 0.07) / 0.20 = 2.3776
        expected = (math.log(150.0 / 100.0) + (0.05 + 0.02) * 1.0) / (0.20 * 1.0)
        assert abs(d1 - expected) < 1e-10


class TestEnrichOptionChain:
    """Tests für enrich_option_chain()."""

    def test_enriches_valid_chain(self, engine):
        """Gültige Option Chain wird um Greeks-Spalten erweitert."""
        chain = pd.DataFrame({
            "underlying": ["AAPL", "AAPL"],
            "strike": [150.0, 160.0],
            "expiration": ["2024-03-15", "2024-03-15"],
            "option_type": ["call", "put"],
            "bid": [5.0, 3.0],
            "ask": [5.5, 3.5],
            "last": [5.25, 3.25],
            "volume": [100, 200],
            "open_interest": [1000, 2000],
            "dte": [30, 30],
            "iv": [0.25, 0.30],
        })
        spot_prices = {"AAPL": 155.0}

        result = engine.enrich_option_chain(chain, spot_prices)

        # Check that Greeks columns exist
        for col in ["delta", "gamma", "theta", "vega", "rho"]:
            assert col in result.columns

        # Check that values are finite numbers (not NaN)
        assert all(np.isfinite(result["delta"]))
        assert all(np.isfinite(result["gamma"]))
        assert all(np.isfinite(result["theta"]))
        assert all(np.isfinite(result["vega"]))
        assert all(np.isfinite(result["rho"]))

    def test_skips_incomplete_contracts(self, engine):
        """Unvollständige Kontrakte erhalten NaN-Werte."""
        chain = pd.DataFrame({
            "underlying": ["AAPL", "AAPL", "MSFT"],
            "strike": [150.0, np.nan, 200.0],
            "expiration": ["2024-03-15", "2024-03-15", "2024-03-15"],
            "option_type": ["call", "call", "put"],
            "bid": [5.0, 3.0, 4.0],
            "ask": [5.5, 3.5, 4.5],
            "last": [5.25, 3.25, 4.25],
            "volume": [100, 200, 300],
            "open_interest": [1000, 2000, 3000],
            "dte": [30, 30, 30],
            "iv": [0.25, 0.30, 0.20],
        })
        spot_prices = {"AAPL": 155.0}  # MSFT not in spot_prices

        result = engine.enrich_option_chain(chain, spot_prices)

        # First row should have valid Greeks
        assert np.isfinite(result.at[0, "delta"])

        # Second row (NaN strike) should have NaN Greeks
        assert np.isnan(result.at[1, "delta"])

        # Third row (MSFT not in spot_prices) should have NaN Greeks
        assert np.isnan(result.at[2, "delta"])

    def test_does_not_modify_original(self, engine):
        """Original DataFrame wird nicht verändert."""
        chain = pd.DataFrame({
            "underlying": ["AAPL"],
            "strike": [150.0],
            "expiration": ["2024-03-15"],
            "option_type": ["call"],
            "bid": [5.0],
            "ask": [5.5],
            "last": [5.25],
            "volume": [100],
            "open_interest": [1000],
            "dte": [30],
            "iv": [0.25],
        })
        spot_prices = {"AAPL": 155.0}

        original_cols = list(chain.columns)
        engine.enrich_option_chain(chain, spot_prices)

        assert list(chain.columns) == original_cols

    def test_empty_chain(self, engine):
        """Leere Option Chain wird korrekt behandelt."""
        chain = pd.DataFrame(columns=[
            "underlying", "strike", "expiration", "option_type",
            "bid", "ask", "last", "volume", "open_interest", "dte", "iv",
        ])
        spot_prices = {"AAPL": 155.0}

        result = engine.enrich_option_chain(chain, spot_prices)

        for col in ["delta", "gamma", "theta", "vega", "rho"]:
            assert col in result.columns
        assert len(result) == 0

    def test_multiple_underlyings(self, engine):
        """Mehrere Underlyings werden korrekt verarbeitet."""
        chain = pd.DataFrame({
            "underlying": ["AAPL", "MSFT", "SPY"],
            "strike": [150.0, 300.0, 450.0],
            "expiration": ["2024-03-15", "2024-03-15", "2024-03-15"],
            "option_type": ["call", "put", "call"],
            "bid": [5.0, 8.0, 10.0],
            "ask": [5.5, 8.5, 10.5],
            "last": [5.25, 8.25, 10.25],
            "volume": [100, 200, 300],
            "open_interest": [1000, 2000, 3000],
            "dte": [30, 45, 60],
            "iv": [0.25, 0.30, 0.15],
        })
        spot_prices = {"AAPL": 155.0, "MSFT": 310.0, "SPY": 460.0}

        result = engine.enrich_option_chain(chain, spot_prices)

        # All rows should have valid Greeks
        for col in ["delta", "gamma", "theta", "vega", "rho"]:
            assert all(np.isfinite(result[col]))
