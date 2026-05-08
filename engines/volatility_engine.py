"""Volatility Engine - Berechnung und Bewertung von Volatilitätskennzahlen.

Berechnet historische Volatilität (HV), extrahiert implizite Volatilität (IV),
berechnet IV Rank und IV Percentile, und weist eine Volatilitätsbewertung zu.
"""

import logging
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("volatility_engine")


class VolatilityRating(str, Enum):
    """Bewertungsstufen für die Volatilität eines Underlyings.

    Basiert auf dem IV Rank mit konfigurierbaren Schwellenwerten.
    """

    LOW = "niedrig"
    MEDIUM = "mittel"
    HIGH = "hoch"
    VERY_HIGH = "sehr hoch"


class VolatilityEngine:
    """Berechnung von Volatilitätskennzahlen.

    Berechnet HV, extrahiert ATM-IV, berechnet IV Rank und IV Percentile,
    und weist eine Volatilitätsbewertung zu.

    Args:
        thresholds: Optionale Schwellenwerte für die Volatilitätsbewertung.
            Dictionary mit Schlüsseln "low", "medium", "high" (obere Grenzen).
            Standard: {"low": 25, "medium": 50, "high": 75}.
    """

    DEFAULT_THRESHOLDS = {"low": 25.0, "medium": 50.0, "high": 75.0}

    def __init__(self, thresholds: Optional[dict[str, float]] = None):
        self.thresholds = thresholds or self.DEFAULT_THRESHOLDS.copy()

    def calculate_historical_volatility(
        self, prices: pd.Series, window: int
    ) -> float:
        """Historische Volatilität über ein Zeitfenster berechnen.

        Berechnet die annualisierte Standardabweichung der logarithmischen
        Renditen über das angegebene Zeitfenster.

        Formel: HV = std(log returns) * sqrt(252)

        Args:
            prices: Zeitreihe der Schlusskurse (mindestens window+1 Werte).
            window: Anzahl Handelstage (typisch: 20, 30 oder 60).

        Returns:
            Annualisierte historische Volatilität als Dezimalzahl
            (z.B. 0.25 für 25%).

        Raises:
            ValueError: Wenn prices zu wenig Datenpunkte enthält oder
                window <= 0.
        """
        if window <= 0:
            raise ValueError(f"Window muss positiv sein, erhalten: {window}")

        if len(prices) < window + 1:
            raise ValueError(
                f"Mindestens {window + 1} Datenpunkte benötigt, "
                f"erhalten: {len(prices)}"
            )

        # Use the last 'window + 1' prices to compute 'window' log returns
        recent_prices = prices.iloc[-(window + 1):]
        log_returns = np.log(recent_prices / recent_prices.shift(1)).dropna()

        # Annualize: multiply by sqrt(252 trading days)
        hv = float(log_returns.std(ddof=1) * np.sqrt(252))
        return hv

    def extract_implied_volatility(self, option_chain: pd.DataFrame) -> float:
        """Implizite Volatilität aus Optionspreisen extrahieren (ATM-IV).

        Extrahiert die ATM (At-The-Money) implizite Volatilität aus der
        Optionskette. ATM wird als der Strike definiert, der dem aktuellen
        Kurs am nächsten liegt.

        Erwartet ein DataFrame mit mindestens den Spalten:
        - strike: Ausübungspreis
        - iv: Implizite Volatilität des Kontrakts
        - option_type: "call" oder "put"

        Wenn eine Spalte 'underlying_price' oder 'spot' vorhanden ist,
        wird diese als Referenzkurs verwendet. Andernfalls wird der
        Mittelwert aller Strikes als Näherung verwendet.

        Args:
            option_chain: DataFrame mit Optionsketten-Daten.

        Returns:
            ATM implizite Volatilität als Dezimalzahl.

        Raises:
            ValueError: Wenn das DataFrame leer ist oder keine gültigen
                IV-Werte enthält.
        """
        if option_chain.empty:
            raise ValueError("Option Chain ist leer")

        if "iv" not in option_chain.columns or "strike" not in option_chain.columns:
            raise ValueError(
                "Option Chain muss 'iv' und 'strike' Spalten enthalten"
            )

        # Filter out rows with missing IV
        valid_chain = option_chain.dropna(subset=["iv"])
        valid_chain = valid_chain[valid_chain["iv"] > 0]

        if valid_chain.empty:
            raise ValueError("Keine gültigen IV-Werte in der Option Chain")

        # Determine spot/underlying price
        spot = None
        for col in ["underlying_price", "spot"]:
            if col in valid_chain.columns:
                spot_values = valid_chain[col].dropna()
                if not spot_values.empty:
                    spot = float(spot_values.iloc[0])
                    break

        if spot is None:
            # Fallback: use midpoint of strike range
            spot = float(
                (valid_chain["strike"].min() + valid_chain["strike"].max()) / 2.0
            )

        # Find ATM strike (closest to spot)
        valid_chain = valid_chain.copy()
        valid_chain["_distance"] = (valid_chain["strike"] - spot).abs()
        atm_row = valid_chain.loc[valid_chain["_distance"].idxmin()]

        atm_iv = float(atm_row["iv"])
        logger.debug(
            "ATM-IV extrahiert: %.4f (Strike=%.2f, Spot=%.2f)",
            atm_iv,
            atm_row["strike"],
            spot,
        )
        return atm_iv

    def calculate_iv_rank(
        self, current_iv: float, iv_history_52w: pd.Series
    ) -> float:
        """IV Rank berechnen.

        Formel: IV Rank = (current_iv - min_52w) / (max_52w - min_52w) * 100

        Der IV Rank zeigt, wo die aktuelle IV im Verhältnis zum
        52-Wochen-Bereich liegt.

        Args:
            current_iv: Aktuelle implizite Volatilität.
            iv_history_52w: Zeitreihe der IV-Werte über 52 Wochen
                (ca. 252 Handelstage).

        Returns:
            IV Rank als Wert zwischen 0 und 100.

        Raises:
            ValueError: Wenn die Historie leer ist.
        """
        if iv_history_52w.empty:
            raise ValueError("IV-Historie darf nicht leer sein")

        iv_min = float(iv_history_52w.min())
        iv_max = float(iv_history_52w.max())

        # If min == max, IV has been constant -> rank is 50 (neutral)
        if iv_max == iv_min:
            return 50.0

        iv_rank = (current_iv - iv_min) / (iv_max - iv_min) * 100.0

        # Clamp to [0, 100]
        return float(np.clip(iv_rank, 0.0, 100.0))

    def calculate_iv_percentile(
        self, current_iv: float, iv_history_252d: pd.Series
    ) -> float:
        """IV Percentile berechnen.

        Formel: IV Percentile = (Anzahl Tage mit IV < current) / total_days * 100

        Das IV Percentile zeigt den Prozentsatz der Tage im letzten Jahr,
        an denen die IV niedriger war als aktuell.

        Args:
            current_iv: Aktuelle implizite Volatilität.
            iv_history_252d: Zeitreihe der IV-Werte über 252 Handelstage.

        Returns:
            IV Percentile als Wert zwischen 0 und 100.

        Raises:
            ValueError: Wenn die Historie leer ist.
        """
        if iv_history_252d.empty:
            raise ValueError("IV-Historie darf nicht leer sein")

        total_days = len(iv_history_252d)
        days_below = int((iv_history_252d < current_iv).sum())

        iv_percentile = (days_below / total_days) * 100.0
        return float(iv_percentile)

    def rate_volatility(self, iv_rank: float) -> VolatilityRating:
        """Volatilitätsbewertung basierend auf IV Rank zuweisen.

        Schwellenwerte (konfigurierbar über __init__):
        - niedrig: 0 bis low_threshold (Standard: 0-25)
        - mittel: low_threshold bis medium_threshold (Standard: 25-50)
        - hoch: medium_threshold bis high_threshold (Standard: 50-75)
        - sehr hoch: high_threshold bis 100 (Standard: 75-100)

        Args:
            iv_rank: IV Rank Wert (0-100).

        Returns:
            VolatilityRating Enum-Wert.
        """
        low_threshold = self.thresholds["low"]
        medium_threshold = self.thresholds["medium"]
        high_threshold = self.thresholds["high"]

        if iv_rank < low_threshold:
            return VolatilityRating.LOW
        elif iv_rank < medium_threshold:
            return VolatilityRating.MEDIUM
        elif iv_rank < high_threshold:
            return VolatilityRating.HIGH
        else:
            return VolatilityRating.VERY_HIGH
