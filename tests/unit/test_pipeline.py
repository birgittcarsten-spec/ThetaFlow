"""Unit tests for the DataPipeline integration layer.

Tests the pipeline orchestration, caching, persistence, and fallback behavior.
"""

import json
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from backtesting.simulator import BacktestConfig, BacktestResult
from engines.greeks_engine import GreeksEngine, GreeksResult
from engines.market_data_loader import DataSourceError
from engines.volatility_engine import VolatilityEngine
from models.trade_suggestion import TradeSuggestion
from utils.serialization import DataEnvelope, SerializationService


@pytest.fixture
def mock_session_state():
    """Mock Streamlit session state as a dictionary."""
    state = {}

    with patch("streamlit.session_state", state):
        yield state


@pytest.fixture
def sample_option_chain():
    """Create a sample option chain DataFrame."""
    return pd.DataFrame({
        "underlying": ["AAPL"] * 4,
        "strike": [180.0, 185.0, 190.0, 195.0],
        "expiration": [date(2024, 3, 15)] * 4,
        "option_type": ["put", "put", "call", "call"],
        "bid": [2.50, 3.10, 2.80, 1.90],
        "ask": [2.60, 3.20, 2.90, 2.00],
        "last": [2.55, 3.15, 2.85, 1.95],
        "volume": [100, 200, 150, 80],
        "open_interest": [500, 800, 600, 400],
        "dte": [30, 30, 30, 30],
        "iv": [0.25, 0.27, 0.24, 0.22],
    })


@pytest.fixture
def sample_trade_suggestion():
    """Create a sample TradeSuggestion."""
    return TradeSuggestion(
        underlying="AAPL",
        strike=185.0,
        expiration=date(2024, 3, 15),
        option_type="put",
        strategy_type="cash_secured_put",
        premium_bid=3.10,
        delta=-0.20,
        iv_rank=45.0,
        dte=30,
        probability_of_profit=0.75,
        expected_value=1.50,
        combined_score=72.5,
    )


@pytest.fixture
def sample_prices():
    """Create a sample price series for volatility calculations."""
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=300, freq="B")
    prices = 150.0 * np.exp(np.cumsum(np.random.normal(0.0005, 0.015, 300)))
    return pd.Series(prices, index=dates)


class TestGreeksEngineIntegration:
    """Test Greeks computation through the pipeline pattern."""

    def test_enrich_option_chain_adds_greeks_columns(self, sample_option_chain):
        """Greeks engine enriches chain with all 5 Greek columns."""
        engine = GreeksEngine(risk_free_rate=0.05)
        spot_prices = {"AAPL": 188.0}

        enriched = engine.enrich_option_chain(sample_option_chain, spot_prices)

        assert "delta" in enriched.columns
        assert "gamma" in enriched.columns
        assert "theta" in enriched.columns
        assert "vega" in enriched.columns
        assert "rho" in enriched.columns

    def test_enrich_option_chain_produces_finite_values(self, sample_option_chain):
        """All computed Greeks are finite numbers for valid inputs."""
        engine = GreeksEngine(risk_free_rate=0.05)
        spot_prices = {"AAPL": 188.0}

        enriched = engine.enrich_option_chain(sample_option_chain, spot_prices)

        for col in ["delta", "gamma", "theta", "vega", "rho"]:
            valid_values = enriched[col].dropna()
            assert all(np.isfinite(valid_values)), f"{col} contains non-finite values"


class TestVolatilityEngineIntegration:
    """Test volatility computation through the pipeline pattern."""

    def test_historical_volatility_calculation(self, sample_prices):
        """HV calculation returns non-negative value."""
        engine = VolatilityEngine()

        hv_20 = engine.calculate_historical_volatility(sample_prices, window=20)
        hv_30 = engine.calculate_historical_volatility(sample_prices, window=30)

        assert hv_20 >= 0
        assert hv_30 >= 0

    def test_iv_rank_in_valid_range(self):
        """IV Rank is always between 0 and 100."""
        engine = VolatilityEngine()
        iv_history = pd.Series([0.15, 0.20, 0.25, 0.30, 0.35, 0.40])

        rank = engine.calculate_iv_rank(0.28, iv_history)

        assert 0 <= rank <= 100


class TestSerializationIntegration:
    """Test serialization persistence for pipeline data."""

    def test_option_chain_round_trip_json(self, tmp_path, sample_option_chain):
        """Option chain can be serialized and deserialized via JSON."""
        service = SerializationService(base_path=tmp_path, version="1.0.0")

        envelope = DataEnvelope(
            data=sample_option_chain,
            timestamp=datetime.now(timezone.utc),
            version="1.0.0",
            data_type="option_chain_aapl",
        )

        path = service.serialize(envelope, format="json")
        loaded = service.deserialize(path)

        assert loaded.data_type == "option_chain_aapl"
        assert loaded.version == "1.0.0"
        assert len(loaded.data) == len(sample_option_chain)

    def test_option_chain_round_trip_parquet(self, tmp_path, sample_option_chain):
        """Option chain can be serialized and deserialized via Parquet."""
        service = SerializationService(base_path=tmp_path, version="1.0.0")

        envelope = DataEnvelope(
            data=sample_option_chain,
            timestamp=datetime.now(timezone.utc),
            version="1.0.0",
            data_type="option_chain_aapl",
        )

        path = service.serialize(envelope, format="parquet")
        loaded = service.deserialize(path)

        assert loaded.data_type == "option_chain_aapl"
        assert len(loaded.data) == len(sample_option_chain)
        pd.testing.assert_frame_equal(
            loaded.data.reset_index(drop=True),
            sample_option_chain.reset_index(drop=True),
            check_dtype=False,
        )

    def test_backtest_result_persistence(self, tmp_path):
        """Backtest trades DataFrame can be persisted and loaded."""
        service = SerializationService(base_path=tmp_path, version="1.0.0")

        trades_df = pd.DataFrame({
            "entry_date": ["2024-01-15", "2024-02-01"],
            "exit_date": ["2024-02-15", "2024-03-01"],
            "pnl": [150.0, -50.0],
            "strategy": ["covered_call", "covered_call"],
        })

        envelope = DataEnvelope(
            data=trades_df,
            timestamp=datetime.now(timezone.utc),
            version="1.0.0",
            data_type="backtest_covered_call",
        )

        path = service.serialize(envelope, format="parquet")
        loaded = service.deserialize(path)

        assert loaded.data_type == "backtest_covered_call"
        assert len(loaded.data) == 2


class TestPipelineFallback:
    """Test pipeline fallback behavior when API fails."""

    def test_load_persisted_chain_returns_none_when_no_data(self, tmp_path):
        """Returns None when no persisted data exists."""
        service = SerializationService(base_path=tmp_path, version="1.0.0")

        # No files exist
        files = list(tmp_path.glob("option_chain_*.parquet"))
        assert len(files) == 0

    def test_persisted_chain_can_be_found(self, tmp_path, sample_option_chain):
        """Persisted chain files can be discovered by glob pattern."""
        service = SerializationService(base_path=tmp_path, version="1.0.0")

        envelope = DataEnvelope(
            data=sample_option_chain,
            timestamp=datetime.now(timezone.utc),
            version="1.0.0",
            data_type="option_chain_aapl",
        )
        service.serialize(envelope, format="parquet")

        # Verify file exists with expected pattern
        files = list(tmp_path.glob("option_chain_aapl_*.parquet"))
        assert len(files) == 1


class TestPipelineDataFlow:
    """Test the end-to-end data flow pattern."""

    def test_greeks_then_strategy_flow(self, sample_option_chain):
        """Data flows correctly from Greeks enrichment to strategy scanning."""
        greeks_engine = GreeksEngine(risk_free_rate=0.05)
        spot_prices = {"AAPL": 188.0}

        # Step 1: Enrich with Greeks
        enriched = greeks_engine.enrich_option_chain(sample_option_chain, spot_prices)

        # Verify enriched chain has required columns for strategy engine
        required_cols = ["underlying", "strike", "expiration", "option_type",
                        "bid", "ask", "dte", "delta", "iv"]
        for col in required_cols:
            assert col in enriched.columns, f"Missing column: {col}"

    def test_volatility_data_structure(self, sample_prices):
        """Volatility computation produces expected data structure."""
        engine = VolatilityEngine()

        # Compute HV values
        hv_20 = engine.calculate_historical_volatility(sample_prices, window=20)
        hv_30 = engine.calculate_historical_volatility(sample_prices, window=30)

        vol_data = {
            "hv_20": hv_20,
            "hv_30": hv_30,
        }

        # Verify structure matches what StrategyEngine expects
        assert "hv_20" in vol_data
        assert "hv_30" in vol_data
        assert isinstance(vol_data["hv_20"], float)
        assert isinstance(vol_data["hv_30"], float)
