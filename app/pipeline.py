"""ThetaFlow AI Platform - Data Pipeline Integration Layer.

Orchestriert den vollständigen Datenfluss:
MarketDataLoader → GreeksEngine → VolatilityEngine → ProbabilityEngine →
StrategyEngine → AIRankingEngine → RiskAnalyzer

Integriert Caching (st.cache_data / st.cache_resource), Session-State-Management
und automatische Persistierung via SerializationService.

Requirements: 1.1, 1.4, 2.3, 5.3, 11.1, 11.2
"""

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from backtesting.simulator import BacktestConfig, BacktestingEngine, BacktestResult
from engines.ai_ranking_engine import AIRankingEngine, RankedSuggestion
from engines.greeks_engine import GreeksEngine
from engines.market_data_loader import DataSourceError, MarketDataLoader
from engines.probability_engine import ProbabilityEngine
from engines.risk_analyzer import RiskAnalyzer, RiskMetrics
from engines.strategy_engine import StrategyEngine
from engines.volatility_engine import VolatilityEngine
from models.config_models import PlatformConfig
from models.trade_suggestion import TradeSuggestion
from utils.serialization import DataEnvelope, SerializationService

logger = logging.getLogger("pipeline")

# TTL for market data cache (5 minutes)
MARKET_DATA_TTL_SECONDS = 300
# TTL for computed results cache (15 minutes)
COMPUTED_DATA_TTL_SECONDS = 900


@st.cache_resource
def _get_platform_config() -> PlatformConfig:
    """Load platform configuration (singleton, cached as resource)."""
    return PlatformConfig.load()


@st.cache_resource
def _get_serialization_service() -> SerializationService:
    """Create SerializationService instance (singleton)."""
    config = _get_platform_config()
    base_path = Path(config.data_path) / "processed"
    return SerializationService(base_path=base_path, version=config.version)


@st.cache_resource
def _get_greeks_engine() -> GreeksEngine:
    """Create GreeksEngine instance (singleton)."""
    config = _get_platform_config()
    risk_free_rate = config.risk_thresholds.get("risk_free_rate", 0.05)
    return GreeksEngine(risk_free_rate=risk_free_rate)


@st.cache_resource
def _get_volatility_engine() -> VolatilityEngine:
    """Create VolatilityEngine instance (singleton)."""
    return VolatilityEngine()


@st.cache_resource
def _get_probability_engine() -> ProbabilityEngine:
    """Create ProbabilityEngine instance (singleton)."""
    return ProbabilityEngine()


@st.cache_resource
def _get_strategy_engine() -> StrategyEngine:
    """Create StrategyEngine instance (singleton)."""
    config = _get_platform_config()
    strategies_config = {}
    for name, strat_config in config.strategies.items():
        strategies_config[name] = {
            "min_iv_rank": strat_config.min_iv_rank,
            "max_iv_rank": strat_config.max_iv_rank,
            "min_delta": strat_config.min_delta,
            "max_delta": strat_config.max_delta,
            "min_dte": strat_config.min_dte,
            "max_dte": strat_config.max_dte,
        }
        if strat_config.exclude_earnings_days is not None:
            strategies_config[name]["exclude_earnings_days"] = (
                strat_config.exclude_earnings_days
            )
    return StrategyEngine(config={"strategies": strategies_config})


@st.cache_resource
def _get_ai_ranking_engine() -> AIRankingEngine:
    """Create AIRankingEngine instance (singleton)."""
    config = _get_platform_config()
    model_path = str(Path(config.model_path) / "xgboost_ranking.json")
    return AIRankingEngine(model_path=model_path)


@st.cache_resource
def _get_risk_analyzer() -> RiskAnalyzer:
    """Create RiskAnalyzer instance (singleton)."""
    config = _get_platform_config()
    return RiskAnalyzer(config=config.risk_thresholds)


class DataPipeline:
    """Orchestrates the full ThetaFlow data pipeline.

    Manages data flow between engines, handles caching via Streamlit
    session state, and integrates SerializationService for persistence.
    """

    def __init__(self):
        """Initialize pipeline with all engine instances."""
        self.config = _get_platform_config()
        self.serialization = _get_serialization_service()
        self.greeks_engine = _get_greeks_engine()
        self.volatility_engine = _get_volatility_engine()
        self.probability_engine = _get_probability_engine()
        self.strategy_engine = _get_strategy_engine()
        self.ai_ranking_engine = _get_ai_ranking_engine()
        self.risk_analyzer = _get_risk_analyzer()

    def initialize(self) -> None:
        """Initialize pipeline and load cached data on startup.

        Sets up session state keys and attempts to load previously
        persisted data as fallback.
        """
        if "pipeline_initialized" not in st.session_state:
            st.session_state.pipeline_initialized = True
            st.session_state.option_chains = {}
            st.session_state.enriched_chains = {}
            st.session_state.volatility_data = {}
            st.session_state.spot_prices = {}
            st.session_state.trade_suggestions = []
            st.session_state.ranked_suggestions = []
            st.session_state.risk_metrics = None
            st.session_state.backtest_results = {}
            st.session_state.last_data_load = None
            st.session_state.pipeline_errors = []

            # Attempt to load cached data from disk
            self._load_cached_data()

    def load_market_data(
        self, underlyings: list[str], loader: Optional[MarketDataLoader] = None
    ) -> dict[str, pd.DataFrame]:
        """Load market data for given underlyings via MarketDataLoader.

        Uses SerializationService as fallback when API connections fail.
        Persists loaded data for future fallback use.

        Args:
            underlyings: List of ticker symbols to load.
            loader: Optional MarketDataLoader instance. If None, data loading
                is skipped and cached data is returned.

        Returns:
            Dictionary mapping underlying symbol to option chain DataFrame.
        """
        option_chains: dict[str, pd.DataFrame] = {}
        spot_prices: dict[str, float] = {}
        errors: list[str] = []

        for symbol in underlyings:
            try:
                if loader is not None:
                    chain = loader.load_option_chain(symbol)
                    option_chains[symbol] = chain
                    logger.info("Option Chain für %s geladen (%d Kontrakte)", symbol, len(chain))

                    # Extract spot price
                    try:
                        stock_data = loader.load_stock_data([symbol])
                        if not stock_data.empty and "price" in stock_data.columns:
                            spot_prices[symbol] = float(
                                stock_data.loc[stock_data["symbol"] == symbol, "price"].iloc[0]
                            )
                    except (DataSourceError, Exception) as e:
                        logger.warning("Spot-Preis für %s nicht verfügbar: %s", symbol, e)
                else:
                    # No loader - use cached data
                    cached = st.session_state.get("option_chains", {}).get(symbol)
                    if cached is not None:
                        option_chains[symbol] = cached
                    else:
                        logger.info("Kein Loader und keine gecachten Daten für %s", symbol)

            except DataSourceError as e:
                logger.warning("API-Fehler für %s: %s - versuche Fallback", symbol, e)
                errors.append(f"{symbol}: {e}")
                # Fallback: load from persisted data
                fallback = self._load_persisted_chain(symbol)
                if fallback is not None:
                    option_chains[symbol] = fallback
                    logger.info("Fallback-Daten für %s geladen", symbol)
                else:
                    logger.warning("Keine Fallback-Daten für %s verfügbar", symbol)

            except Exception as e:
                logger.error("Unerwarteter Fehler für %s: %s", symbol, e)
                errors.append(f"{symbol}: {e}")

        # Update session state
        st.session_state.option_chains = option_chains
        st.session_state.spot_prices.update(spot_prices)
        st.session_state.last_data_load = datetime.now(timezone.utc)
        st.session_state.pipeline_errors = errors

        # Persist loaded chains
        self._persist_option_chains(option_chains)

        return option_chains

    def compute_greeks(
        self, chain: pd.DataFrame, spot_prices: Optional[dict[str, float]] = None
    ) -> pd.DataFrame:
        """Enrich option chain with Greeks calculations.

        Args:
            chain: Option chain DataFrame with required columns.
            spot_prices: Dictionary mapping underlying to spot price.
                If None, uses session state spot prices.

        Returns:
            Enriched DataFrame with delta, gamma, theta, vega, rho columns.
        """
        if spot_prices is None:
            spot_prices = st.session_state.get("spot_prices", {})

        enriched = self.greeks_engine.enrich_option_chain(chain, spot_prices)

        # Persist enriched chain
        self._persist_data(enriched, "greeks")

        return enriched

    def compute_volatility(
        self, prices: pd.Series, option_chain: Optional[pd.DataFrame] = None
    ) -> dict:
        """Calculate volatility metrics for an underlying.

        Args:
            prices: Historical price series for HV calculation.
            option_chain: Optional option chain for IV extraction.

        Returns:
            Dictionary with hv_20, hv_30, hv_60, iv_current, iv_rank,
            iv_percentile, and rating.
        """
        vol_data = {}

        # Historical Volatility for different windows
        if len(prices) >= 61:
            vol_data["hv_60"] = self.volatility_engine.calculate_historical_volatility(
                prices, window=60
            )
        if len(prices) >= 31:
            vol_data["hv_30"] = self.volatility_engine.calculate_historical_volatility(
                prices, window=30
            )
        if len(prices) >= 21:
            vol_data["hv_20"] = self.volatility_engine.calculate_historical_volatility(
                prices, window=20
            )

        # Implied Volatility from option chain
        if option_chain is not None and not option_chain.empty:
            try:
                iv_current = self.volatility_engine.extract_implied_volatility(option_chain)
                vol_data["iv_current"] = iv_current

                # IV Rank and Percentile (use HV history as proxy if no IV history)
                if len(prices) >= 253:
                    # Use price-derived volatility as IV history proxy
                    iv_history = prices.rolling(window=20).std() * (252 ** 0.5) / prices
                    iv_history = iv_history.dropna()
                    if not iv_history.empty:
                        vol_data["iv_rank"] = self.volatility_engine.calculate_iv_rank(
                            iv_current, iv_history.tail(252)
                        )
                        vol_data["iv_percentile"] = (
                            self.volatility_engine.calculate_iv_percentile(
                                iv_current, iv_history.tail(252)
                            )
                        )
                        vol_data["rating"] = self.volatility_engine.rate_volatility(
                            vol_data["iv_rank"]
                        ).value
            except (ValueError, Exception) as e:
                logger.warning("IV-Berechnung fehlgeschlagen: %s", e)

        return vol_data

    def scan_strategies(
        self,
        enriched_chain: pd.DataFrame,
        volatility_data: dict,
        earnings: Optional[dict[str, list]] = None,
    ) -> list[TradeSuggestion]:
        """Run all strategy scanners on enriched option chain.

        Args:
            enriched_chain: Option chain enriched with Greeks.
            volatility_data: Volatility metrics per underlying.
            earnings: Optional earnings calendar per underlying.

        Returns:
            List of TradeSuggestion objects sorted by combined_score.
        """
        if earnings is None:
            earnings = {}

        all_suggestions: list[TradeSuggestion] = []

        try:
            covered_calls = self.strategy_engine.scan_covered_calls(
                enriched_chain, volatility_data
            )
            all_suggestions.extend(covered_calls)
        except Exception as e:
            logger.warning("Covered Call Scan fehlgeschlagen: %s", e)

        try:
            cash_secured_puts = self.strategy_engine.scan_cash_secured_puts(
                enriched_chain, volatility_data, earnings
            )
            all_suggestions.extend(cash_secured_puts)
        except Exception as e:
            logger.warning("Cash Secured Put Scan fehlgeschlagen: %s", e)

        try:
            wheel = self.strategy_engine.scan_wheel_strategy(
                enriched_chain, volatility_data
            )
            all_suggestions.extend(wheel)
        except Exception as e:
            logger.warning("Wheel Strategy Scan fehlgeschlagen: %s", e)

        try:
            iron_condors = self.strategy_engine.scan_iron_condors(
                enriched_chain, volatility_data
            )
            all_suggestions.extend(iron_condors)
        except Exception as e:
            logger.warning("Iron Condor Scan fehlgeschlagen: %s", e)

        # Sort by combined_score descending
        all_suggestions.sort(key=lambda s: s.combined_score, reverse=True)

        # Update session state
        st.session_state.trade_suggestions = all_suggestions

        return all_suggestions

    def rank_suggestions(
        self,
        suggestions: list[TradeSuggestion],
        market_context: Optional[dict] = None,
    ) -> list[RankedSuggestion]:
        """Rank trade suggestions using AI engine.

        Args:
            suggestions: List of TradeSuggestion to rank.
            market_context: Optional market context for ML features.

        Returns:
            List of RankedSuggestion sorted by ai_score descending.
        """
        if market_context is None:
            market_context = {}

        ranked = self.ai_ranking_engine.rank_suggestions(suggestions, market_context)

        # Update session state
        st.session_state.ranked_suggestions = ranked

        return ranked

    def compute_risk(
        self,
        portfolio: pd.DataFrame,
        market_data: Optional[pd.DataFrame] = None,
    ) -> RiskMetrics:
        """Compute risk metrics for the portfolio.

        Args:
            portfolio: DataFrame with portfolio positions.
            market_data: Optional market data for VaR calculation.

        Returns:
            RiskMetrics with all risk indicators.
        """
        if market_data is None:
            market_data = pd.DataFrame()

        metrics = self.risk_analyzer.calculate_risk_metrics(portfolio, market_data)

        # Update session state
        st.session_state.risk_metrics = metrics

        return metrics

    def run_backtest(self, config: BacktestConfig) -> Optional[BacktestResult]:
        """Run a backtest with the given configuration.

        Persists results via SerializationService for later retrieval.

        Args:
            config: BacktestConfig with strategy, dates, and parameters.

        Returns:
            BacktestResult or None if backtest fails.
        """
        try:
            engine = BacktestingEngine(config)

            # Load historical data (would come from MarketDataLoader in production)
            historical_chains = st.session_state.get("option_chains", {})
            if not historical_chains:
                logger.warning("Keine historischen Daten für Backtest verfügbar")
                return None

            # Combine all chains into one DataFrame
            all_chains = pd.concat(
                list(historical_chains.values()), ignore_index=True
            ) if historical_chains else pd.DataFrame()

            # Get historical prices from session state
            historical_prices = st.session_state.get("historical_prices", pd.DataFrame())

            if all_chains.empty:
                logger.warning("Keine Option-Chain-Daten für Backtest")
                return None

            result = engine.run_backtest(all_chains, historical_prices)

            # Persist backtest result
            self._persist_backtest_result(config, result)

            # Update session state
            backtest_key = f"{config.strategy_type}_{config.start_date}_{config.end_date}"
            st.session_state.backtest_results[backtest_key] = result

            return result

        except Exception as e:
            logger.error("Backtest fehlgeschlagen: %s", e)
            return None

    # --- Persistence Methods (Task 17.2) ---

    def _persist_option_chains(self, chains: dict[str, pd.DataFrame]) -> None:
        """Persist option chains to disk for fallback use."""
        for symbol, chain in chains.items():
            if chain.empty:
                continue
            try:
                envelope = DataEnvelope(
                    data=chain,
                    timestamp=datetime.now(timezone.utc),
                    version=self.config.version,
                    data_type=f"option_chain_{symbol.lower()}",
                )
                self.serialization.serialize(envelope, format="parquet")
                logger.debug("Option Chain für %s persistiert", symbol)
            except Exception as e:
                logger.warning("Persistierung für %s fehlgeschlagen: %s", symbol, e)

    def _persist_data(self, data: pd.DataFrame, data_type: str) -> None:
        """Persist computed data (Greeks, volatility, etc.) to disk."""
        if data.empty:
            return
        try:
            envelope = DataEnvelope(
                data=data,
                timestamp=datetime.now(timezone.utc),
                version=self.config.version,
                data_type=data_type,
            )
            self.serialization.serialize(envelope, format="parquet")
            logger.debug("Daten vom Typ '%s' persistiert", data_type)
        except Exception as e:
            logger.warning("Persistierung für '%s' fehlgeschlagen: %s", data_type, e)

    def _persist_backtest_result(
        self, config: BacktestConfig, result: BacktestResult
    ) -> None:
        """Persist backtest results for later retrieval."""
        try:
            # Save trades DataFrame
            if result.trades is not None and not result.trades.empty:
                envelope = DataEnvelope(
                    data=result.trades,
                    timestamp=datetime.now(timezone.utc),
                    version=self.config.version,
                    data_type=f"backtest_{config.strategy_type}",
                )
                backtest_path = Path(self.config.data_path) / "backtest_results"
                backtest_service = SerializationService(
                    base_path=backtest_path, version=self.config.version
                )
                backtest_service.serialize(envelope, format="parquet")
                logger.info(
                    "Backtest-Ergebnis für %s persistiert", config.strategy_type
                )

            # Save equity curve as separate file
            if result.equity_curve is not None and not result.equity_curve.empty:
                equity_df = pd.DataFrame(
                    {"equity": result.equity_curve.values},
                    index=result.equity_curve.index,
                )
                equity_envelope = DataEnvelope(
                    data=equity_df,
                    timestamp=datetime.now(timezone.utc),
                    version=self.config.version,
                    data_type=f"backtest_equity_{config.strategy_type}",
                )
                backtest_path = Path(self.config.data_path) / "backtest_results"
                backtest_service = SerializationService(
                    base_path=backtest_path, version=self.config.version
                )
                backtest_service.serialize(equity_envelope, format="parquet")
        except Exception as e:
            logger.warning("Backtest-Persistierung fehlgeschlagen: %s", e)

    def _load_persisted_chain(self, symbol: str) -> Optional[pd.DataFrame]:
        """Load most recent persisted option chain for a symbol."""
        try:
            data_dir = Path(self.config.data_path) / "processed"
            if not data_dir.exists():
                return None

            # Find most recent file for this symbol
            pattern = f"option_chain_{symbol.lower()}_*.parquet"
            files = sorted(data_dir.glob(pattern), reverse=True)

            if not files:
                # Try JSON fallback
                pattern_json = f"option_chain_{symbol.lower()}_*.json"
                files = sorted(data_dir.glob(pattern_json), reverse=True)

            if files:
                envelope = self.serialization.deserialize(files[0])
                logger.info(
                    "Gecachte Daten für %s geladen (Stand: %s)",
                    symbol,
                    envelope.timestamp,
                )
                return envelope.data

            return None
        except Exception as e:
            logger.warning("Laden gecachter Daten für %s fehlgeschlagen: %s", symbol, e)
            return None

    def _load_cached_data(self) -> None:
        """Load all available cached data on startup."""
        config = self.config
        data_dir = Path(config.data_path) / "processed"

        if not data_dir.exists():
            return

        # Load cached option chains
        for symbol in config.underlyings:
            chain = self._load_persisted_chain(symbol)
            if chain is not None:
                st.session_state.option_chains[symbol] = chain

        # Load cached backtest results
        backtest_dir = Path(config.data_path) / "backtest_results"
        if backtest_dir.exists():
            for f in backtest_dir.glob("backtest_*.parquet"):
                try:
                    envelope = self.serialization.deserialize(f)
                    key = f.stem  # e.g., "backtest_covered_call_20240115_103000"
                    st.session_state.backtest_results[key] = envelope.data
                except Exception as e:
                    logger.warning("Backtest-Ergebnis '%s' nicht ladbar: %s", f.name, e)

        if st.session_state.option_chains:
            logger.info(
                "Gecachte Daten geladen: %d Underlyings",
                len(st.session_state.option_chains),
            )


def get_pipeline() -> DataPipeline:
    """Get or create the DataPipeline instance.

    Uses Streamlit session state to maintain a single pipeline instance
    across reruns.

    Returns:
        Initialized DataPipeline instance.
    """
    if "data_pipeline" not in st.session_state:
        pipeline = DataPipeline()
        pipeline.initialize()
        st.session_state.data_pipeline = pipeline
    return st.session_state.data_pipeline
