"""Strategy Engine - Identifikation und Filterung von Handelsvorschlägen.

Filtert Optionsketten basierend auf konfigurierbaren Strategieparametern
(IV Rank, Delta, DTE, Earnings) und berechnet einen kombinierten Score
aus Prämie, Wahrscheinlichkeit und Risiko.
"""

import logging
from dataclasses import dataclass
from datetime import date
from typing import Optional

import pandas as pd

from models.trade_suggestion import TradeSuggestion

logger = logging.getLogger("strategy_engine")


@dataclass
class StrategyFilter:
    """Filterkriterien für eine Strategie.

    Attributes:
        min_iv_rank: Minimaler IV Rank (0-100).
        max_iv_rank: Maximaler IV Rank (0-100).
        min_delta: Minimales Delta (absolut).
        max_delta: Maximales Delta (absolut).
        min_dte: Minimale Restlaufzeit in Tagen.
        max_dte: Maximale Restlaufzeit in Tagen.
        exclude_earnings_within_days: Earnings-Ausschluss in Tagen (None = kein Ausschluss).
    """

    min_iv_rank: float
    max_iv_rank: float
    min_delta: float
    max_delta: float
    min_dte: int
    max_dte: int
    exclude_earnings_within_days: Optional[int] = None


class StrategyEngine:
    """Strategieerkennung, Filterung und Scoring.

    Identifiziert Handelsvorschläge basierend auf konfigurierbaren Filtern
    und berechnet einen kombinierten Score für die Priorisierung.

    Args:
        config: Dictionary mit Strategiekonfiguration (aus strategies.yaml).
    """

    def __init__(self, config: dict):
        self.config = config
        self.filters = self._load_filters(config)
        self.scoring_weights = self._load_scoring_weights(config)

    def scan_covered_calls(
        self,
        enriched_chain: pd.DataFrame,
        volatility_data: dict,
    ) -> list[TradeSuggestion]:
        """Covered Call Vorschläge generieren.

        Filter: IV_Rank > 25, Delta 0.15-0.30, DTE 20-45.

        Args:
            enriched_chain: DataFrame mit Optionskette inkl. Greeks.
            volatility_data: Dict mapping underlying -> {"iv_rank": float, ...}.

        Returns:
            Liste von TradeSuggestion, absteigend nach combined_score sortiert.
        """
        strategy_filter = self.filters.get("covered_call")
        if strategy_filter is None:
            logger.warning("Keine Filter für covered_call konfiguriert")
            return []

        weights = self.scoring_weights.get(
            "covered_call", {"premium": 0.4, "probability": 0.35, "risk": 0.25}
        )

        # Filter for calls only
        calls = enriched_chain[enriched_chain["option_type"] == "call"].copy()
        if calls.empty:
            return []

        filtered = self._apply_filter(calls, strategy_filter, volatility_data)
        return self._build_suggestions(
            filtered, volatility_data, "covered_call", "call", weights
        )

    def scan_cash_secured_puts(
        self,
        enriched_chain: pd.DataFrame,
        volatility_data: dict,
        earnings: dict[str, list[date]],
    ) -> list[TradeSuggestion]:
        """Cash Secured Put Vorschläge generieren.

        Filter: IV_Rank > 30, Delta 0.10-0.25, keine Earnings in 7 Tagen.

        Args:
            enriched_chain: DataFrame mit Optionskette inkl. Greeks.
            volatility_data: Dict mapping underlying -> {"iv_rank": float, ...}.
            earnings: Dict mapping underlying -> list[date] (Earnings-Termine).

        Returns:
            Liste von TradeSuggestion, absteigend nach combined_score sortiert.
        """
        strategy_filter = self.filters.get("cash_secured_put")
        if strategy_filter is None:
            logger.warning("Keine Filter für cash_secured_put konfiguriert")
            return []

        weights = self.scoring_weights.get(
            "cash_secured_put", {"premium": 0.35, "probability": 0.40, "risk": 0.25}
        )

        # Filter for puts only
        puts = enriched_chain[enriched_chain["option_type"] == "put"].copy()
        if puts.empty:
            return []

        filtered = self._apply_filter(
            puts, strategy_filter, volatility_data, earnings
        )
        return self._build_suggestions(
            filtered, volatility_data, "cash_secured_put", "put", weights
        )

    def scan_wheel_strategy(
        self,
        enriched_chain: pd.DataFrame,
        volatility_data: dict,
    ) -> list[TradeSuggestion]:
        """Wheel Strategy Vorschläge generieren.

        Verwendet die gleichen Filter wie Covered Call für Puts.
        Filter: IV_Rank > 25, Delta 0.15-0.30, DTE 20-45.

        Args:
            enriched_chain: DataFrame mit Optionskette inkl. Greeks.
            volatility_data: Dict mapping underlying -> {"iv_rank": float, ...}.

        Returns:
            Liste von TradeSuggestion, absteigend nach combined_score sortiert.
        """
        strategy_filter = self.filters.get("wheel")
        if strategy_filter is None:
            logger.warning("Keine Filter für wheel konfiguriert")
            return []

        weights = self.scoring_weights.get(
            "wheel", {"premium": 0.35, "probability": 0.35, "risk": 0.30}
        )

        # Wheel strategy uses puts (selling puts to potentially get assigned)
        puts = enriched_chain[enriched_chain["option_type"] == "put"].copy()
        if puts.empty:
            return []

        filtered = self._apply_filter(puts, strategy_filter, volatility_data)
        return self._build_suggestions(
            filtered, volatility_data, "wheel", "put", weights
        )

    def scan_iron_condors(
        self,
        enriched_chain: pd.DataFrame,
        volatility_data: dict,
    ) -> list[TradeSuggestion]:
        """Iron Condor Vorschläge generieren.

        Filter: IV_Rank > 40, Delta 0.10-0.20, DTE 30-60.

        Args:
            enriched_chain: DataFrame mit Optionskette inkl. Greeks.
            volatility_data: Dict mapping underlying -> {"iv_rank": float, ...}.

        Returns:
            Liste von TradeSuggestion, absteigend nach combined_score sortiert.
        """
        strategy_filter = self.filters.get("iron_condor")
        if strategy_filter is None:
            logger.warning("Keine Filter für iron_condor konfiguriert")
            return []

        weights = self.scoring_weights.get(
            "iron_condor", {"premium": 0.30, "probability": 0.45, "risk": 0.25}
        )

        # Iron Condor uses both puts and calls
        filtered = self._apply_filter(
            enriched_chain, strategy_filter, volatility_data
        )
        return self._build_suggestions(
            filtered, volatility_data, "iron_condor", None, weights
        )

    def calculate_combined_score(
        self,
        premium: float,
        probability: float,
        risk: float,
        weights: Optional[dict[str, float]] = None,
    ) -> float:
        """Kombinierten Score aus Prämie, Wahrscheinlichkeit und Risiko berechnen.

        Der Score wird als gewichtete Summe berechnet und auf den Bereich 0-100 normiert.

        Args:
            premium: Normalisierter Prämien-Score (0.0 - 1.0).
            probability: Gewinnwahrscheinlichkeit (0.0 - 1.0).
            risk: Risiko-Score (0.0 - 1.0), wobei höher = besser (geringeres Risiko).
            weights: Optionale Gewichtung {"premium": w1, "probability": w2, "risk": w3}.

        Returns:
            Kombinierter Score im Bereich 0-100, gerundet auf 2 Dezimalstellen.
        """
        if weights is None:
            weights = {"premium": 0.4, "probability": 0.35, "risk": 0.25}

        # Clamp inputs to [0, 1]
        premium = max(0.0, min(1.0, premium))
        probability = max(0.0, min(1.0, probability))
        risk = max(0.0, min(1.0, risk))

        score = (
            weights["premium"] * premium
            + weights["probability"] * probability
            + weights["risk"] * risk
        ) * 100.0

        return round(max(0.0, min(100.0, score)), 2)

    def _apply_filter(
        self,
        chain: pd.DataFrame,
        strategy_filter: StrategyFilter,
        volatility_data: dict,
        earnings: Optional[dict[str, list[date]]] = None,
    ) -> pd.DataFrame:
        """Filterkriterien auf Option Chain anwenden.

        Args:
            chain: DataFrame mit Optionskette.
            strategy_filter: Filterkriterien.
            volatility_data: Volatilitätsdaten pro Underlying.
            earnings: Optionale Earnings-Termine pro Underlying.

        Returns:
            Gefiltertes DataFrame.
        """
        if chain.empty:
            return chain

        filtered = chain.copy()

        # Filter by DTE
        filtered = filtered[
            (filtered["dte"] >= strategy_filter.min_dte)
            & (filtered["dte"] <= strategy_filter.max_dte)
        ]

        # Filter by absolute delta
        filtered = filtered[
            (filtered["delta"].abs() >= strategy_filter.min_delta)
            & (filtered["delta"].abs() <= strategy_filter.max_delta)
        ]

        # Filter by IV Rank from volatility_data
        if volatility_data:
            valid_underlyings = [
                symbol
                for symbol, data in volatility_data.items()
                if data.get("iv_rank", 0) >= strategy_filter.min_iv_rank
                and data.get("iv_rank", 0) <= strategy_filter.max_iv_rank
            ]
            filtered = filtered[filtered["underlying"].isin(valid_underlyings)]

        # Filter by earnings exclusion
        if (
            strategy_filter.exclude_earnings_within_days is not None
            and earnings is not None
        ):
            filtered = self._exclude_earnings(
                filtered, earnings, strategy_filter.exclude_earnings_within_days
            )

        return filtered

    def _exclude_earnings(
        self,
        chain: pd.DataFrame,
        earnings: dict[str, list[date]],
        exclude_days: int,
    ) -> pd.DataFrame:
        """Optionen ausschließen, deren Underlying Earnings innerhalb von exclude_days hat.

        Args:
            chain: DataFrame mit Optionskette.
            earnings: Earnings-Termine pro Underlying.
            exclude_days: Anzahl Tage vor Earnings, die ausgeschlossen werden.

        Returns:
            Gefiltertes DataFrame ohne Optionen nahe Earnings.
        """
        if chain.empty:
            return chain

        today = date.today()
        exclude_symbols = set()

        for symbol, dates in earnings.items():
            for earnings_date in dates:
                if isinstance(earnings_date, date):
                    days_until = (earnings_date - today).days
                    if 0 <= days_until <= exclude_days:
                        exclude_symbols.add(symbol)
                        break

        if exclude_symbols:
            chain = chain[~chain["underlying"].isin(exclude_symbols)]

        return chain

    def _build_suggestions(
        self,
        filtered: pd.DataFrame,
        volatility_data: dict,
        strategy_type: str,
        option_type: Optional[str],
        weights: dict[str, float],
    ) -> list[TradeSuggestion]:
        """TradeSuggestion-Objekte aus gefiltertem DataFrame erstellen.

        Args:
            filtered: Gefiltertes DataFrame.
            volatility_data: Volatilitätsdaten pro Underlying.
            strategy_type: Strategietyp (z.B. "covered_call").
            option_type: Optionstyp ("call", "put", oder None für gemischt).
            weights: Scoring-Gewichtung.

        Returns:
            Liste von TradeSuggestion, absteigend nach combined_score sortiert.
        """
        if filtered.empty:
            return []

        suggestions = []
        # Normalize premium for scoring: use bid relative to max bid in set
        max_bid = filtered["bid"].max() if filtered["bid"].max() > 0 else 1.0

        for _, row in filtered.iterrows():
            underlying = row["underlying"]
            iv_rank = volatility_data.get(underlying, {}).get("iv_rank", 0.0)

            # Premium score: normalized bid (0-1)
            premium_score = row["bid"] / max_bid if max_bid > 0 else 0.0

            # Probability score: use delta as proxy for probability OTM
            # Lower absolute delta = higher probability of profit for sellers
            abs_delta = abs(row["delta"])
            probability_score = 1.0 - abs_delta

            # Risk score: combination of DTE and IV rank
            # Moderate DTE and high IV rank = better risk/reward
            dte_score = 1.0 - abs(row["dte"] - 30) / 30.0
            dte_score = max(0.0, min(1.0, dte_score))
            risk_score = dte_score

            combined_score = self.calculate_combined_score(
                premium_score, probability_score, risk_score, weights
            )

            # Calculate probability of profit (approximation from delta)
            probability_of_profit = round(1.0 - abs_delta, 2)

            # Expected value approximation
            premium_bid = row["bid"]
            max_loss = row["strike"] * 0.1  # Simplified max loss estimate
            expected_value = round(
                probability_of_profit * premium_bid
                - (1.0 - probability_of_profit) * max_loss,
                2,
            )

            # Determine expiration as date
            expiration = row["expiration"]
            if isinstance(expiration, str):
                expiration = date.fromisoformat(expiration)

            actual_option_type = option_type if option_type else row["option_type"]

            suggestion = TradeSuggestion(
                underlying=underlying,
                strike=float(row["strike"]),
                expiration=expiration,
                option_type=actual_option_type,
                strategy_type=strategy_type,
                premium_bid=float(row["bid"]),
                delta=float(row["delta"]),
                iv_rank=float(iv_rank),
                dte=int(row["dte"]),
                probability_of_profit=probability_of_profit,
                expected_value=expected_value,
                combined_score=combined_score,
            )
            suggestions.append(suggestion)

        # Sort descending by combined_score
        suggestions.sort(key=lambda s: s.combined_score, reverse=True)
        return suggestions

    def _load_filters(self, config: dict) -> dict[str, StrategyFilter]:
        """Strategiefilter aus Konfiguration laden.

        Args:
            config: Konfigurationsdictionary.

        Returns:
            Dict mapping Strategiename -> StrategyFilter.
        """
        filters = {}
        strategies = config.get("strategies", {})

        for strategy_name, strategy_config in strategies.items():
            filter_config = strategy_config.get("filters", strategy_config)
            try:
                strategy_filter = StrategyFilter(
                    min_iv_rank=float(filter_config.get("min_iv_rank", 0)),
                    max_iv_rank=float(filter_config.get("max_iv_rank", 100)),
                    min_delta=float(filter_config.get("min_delta", 0.10)),
                    max_delta=float(filter_config.get("max_delta", 0.30)),
                    min_dte=int(filter_config.get("min_dte", 20)),
                    max_dte=int(filter_config.get("max_dte", 45)),
                    exclude_earnings_within_days=(
                        int(filter_config["exclude_earnings_days"])
                        if filter_config.get("exclude_earnings_days") is not None
                        else None
                    ),
                )
                filters[strategy_name] = strategy_filter
            except (ValueError, TypeError) as e:
                logger.error(
                    "Fehler beim Laden der Filter für %s: %s", strategy_name, e
                )

        return filters

    def _load_scoring_weights(self, config: dict) -> dict[str, dict[str, float]]:
        """Scoring-Gewichtungen aus Konfiguration laden.

        Args:
            config: Konfigurationsdictionary.

        Returns:
            Dict mapping Strategiename -> {"premium": w1, "probability": w2, "risk": w3}.
        """
        weights = {}
        strategies = config.get("strategies", {})

        for strategy_name, strategy_config in strategies.items():
            scoring = strategy_config.get("scoring", {})
            weights[strategy_name] = {
                "premium": float(scoring.get("premium_weight", 0.4)),
                "probability": float(scoring.get("probability_weight", 0.35)),
                "risk": float(scoring.get("risk_weight", 0.25)),
            }

        return weights
