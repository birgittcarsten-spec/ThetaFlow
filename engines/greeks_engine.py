"""Greeks Engine - Berechnung der Options-Greeks mittels Black-Scholes-Modell.

Berechnet Delta, Gamma, Theta, Vega und Rho für Optionskontrakte
und erweitert Option Chain DataFrames um die berechneten Greeks-Spalten.
"""

import logging
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

from utils.validators import validate_option_params

logger = logging.getLogger("greeks_engine")


@dataclass
class GreeksResult:
    """Ergebnis der Greeks-Berechnung für einen Kontrakt.

    Attributes:
        delta: Sensitivität gegenüber Kursänderung des Underlyings.
        gamma: Änderungsrate von Delta bei Kursänderung.
        theta: Zeitwertverfall pro Tag (in USD).
        vega: Sensitivität gegenüber Volatilitätsänderung (pro 1% IV-Änderung).
        rho: Sensitivität gegenüber Zinsänderung (pro 1% Zinsänderung).
    """

    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float


class GreeksEngine:
    """Berechnung der Options-Greeks mittels Black-Scholes-Modell.

    Args:
        risk_free_rate: Risikofreier Zinssatz (annualisiert, z.B. 0.05 für 5%).
    """

    def __init__(self, risk_free_rate: float = 0.05):
        self.risk_free_rate = risk_free_rate

    def calculate_greeks(
        self,
        spot: float,
        strike: float,
        dte: int,
        iv: float,
        option_type: str,
        risk_free_rate: Optional[float] = None,
    ) -> GreeksResult:
        """Greeks für einen einzelnen Kontrakt berechnen (Black-Scholes).

        Args:
            spot: Aktueller Kurs des Underlyings.
            strike: Ausübungspreis der Option.
            dte: Days to Expiration (Restlaufzeit in Tagen).
            iv: Implizite Volatilität (als Dezimalzahl, z.B. 0.25 für 25%).
            option_type: "call" oder "put".
            risk_free_rate: Optionaler risikofreier Zinssatz (überschreibt Instanz-Default).

        Returns:
            GreeksResult mit Delta, Gamma, Theta, Vega, Rho.

        Raises:
            ValueError: Wenn Eingabeparameter ungültig sind.
        """
        validation = validate_option_params(spot, strike, dte, iv, option_type)
        if not validation.is_valid:
            raise ValueError(
                f"Ungültige Optionsparameter: {'; '.join(validation.errors)}"
            )

        r = risk_free_rate if risk_free_rate is not None else self.risk_free_rate
        t = dte / 365.0  # Annualisierte Zeit
        sigma = iv
        option_type_lower = option_type.lower()

        d1 = self._d1(spot, strike, t, r, sigma)
        d2 = self._d2(d1, sigma, t)

        # Delta
        if option_type_lower == "call":
            delta = norm.cdf(d1)
        else:
            delta = norm.cdf(d1) - 1.0

        # Gamma (identisch für Call und Put)
        gamma = norm.pdf(d1) / (spot * sigma * math.sqrt(t))

        # Theta (pro Tag)
        common_theta = -(spot * norm.pdf(d1) * sigma) / (2.0 * math.sqrt(t))
        if option_type_lower == "call":
            theta = common_theta - r * strike * math.exp(-r * t) * norm.cdf(d2)
        else:
            theta = common_theta + r * strike * math.exp(-r * t) * norm.cdf(-d2)
        # Theta per day (annualized formula divided by 365)
        theta = theta / 365.0

        # Vega (pro 1% IV-Änderung, daher /100)
        vega = spot * norm.pdf(d1) * math.sqrt(t) / 100.0

        # Rho (pro 1% Zinsänderung, daher /100)
        if option_type_lower == "call":
            rho = strike * t * math.exp(-r * t) * norm.cdf(d2) / 100.0
        else:
            rho = -strike * t * math.exp(-r * t) * norm.cdf(-d2) / 100.0

        return GreeksResult(
            delta=delta,
            gamma=gamma,
            theta=theta,
            vega=vega,
            rho=rho,
        )

    def enrich_option_chain(
        self, chain: pd.DataFrame, spot_prices: dict[str, float]
    ) -> pd.DataFrame:
        """Option Chain um Greeks-Spalten erweitern.

        Fügt Spalten hinzu: delta, gamma, theta, vega, rho.
        Kontrakte mit unvollständigen Daten werden übersprungen (NaN).

        Args:
            chain: DataFrame mit Spalten: underlying, strike, expiration,
                   option_type, bid, ask, last, volume, open_interest, dte, iv.
            spot_prices: Dictionary mit Underlying -> aktueller Kurs.

        Returns:
            DataFrame mit zusätzlichen Greeks-Spalten.
        """
        result = chain.copy()

        # Initialize Greeks columns with NaN
        for col in ["delta", "gamma", "theta", "vega", "rho"]:
            result[col] = np.nan

        for idx, row in result.iterrows():
            underlying = row.get("underlying")
            strike = row.get("strike")
            dte = row.get("dte")
            iv = row.get("iv")
            option_type = row.get("option_type")

            # Get spot price for this underlying
            spot = spot_prices.get(underlying) if underlying else None

            # Check for incomplete data
            if not self._is_valid_row(spot, strike, dte, iv, option_type):
                logger.warning(
                    "Unvollständige Daten für Kontrakt bei Index %s "
                    "(underlying=%s, strike=%s, dte=%s, iv=%s, option_type=%s) - "
                    "übersprungen",
                    idx,
                    underlying,
                    strike,
                    dte,
                    iv,
                    option_type,
                )
                continue

            try:
                greeks = self.calculate_greeks(
                    spot=float(spot),
                    strike=float(strike),
                    dte=int(dte),
                    iv=float(iv),
                    option_type=str(option_type),
                )
                result.at[idx, "delta"] = greeks.delta
                result.at[idx, "gamma"] = greeks.gamma
                result.at[idx, "theta"] = greeks.theta
                result.at[idx, "vega"] = greeks.vega
                result.at[idx, "rho"] = greeks.rho
            except (ValueError, ZeroDivisionError, OverflowError) as e:
                logger.warning(
                    "Fehler bei Greeks-Berechnung für Kontrakt bei Index %s: %s",
                    idx,
                    e,
                )
                continue

        return result

    @staticmethod
    def _d1(spot: float, strike: float, t: float, r: float, sigma: float) -> float:
        """d1-Parameter der Black-Scholes-Formel.

        d1 = (ln(S/K) + (r + σ²/2) * T) / (σ * √T)

        Args:
            spot: Aktueller Kurs (S).
            strike: Ausübungspreis (K).
            t: Zeit bis Verfall in Jahren (T).
            r: Risikofreier Zinssatz.
            sigma: Implizite Volatilität (σ).

        Returns:
            d1-Wert.
        """
        return (math.log(spot / strike) + (r + sigma**2 / 2.0) * t) / (
            sigma * math.sqrt(t)
        )

    @staticmethod
    def _d2(d1: float, sigma: float, t: float) -> float:
        """d2-Parameter der Black-Scholes-Formel.

        d2 = d1 - σ * √T

        Args:
            d1: Berechneter d1-Wert.
            sigma: Implizite Volatilität (σ).
            t: Zeit bis Verfall in Jahren (T).

        Returns:
            d2-Wert.
        """
        return d1 - sigma * math.sqrt(t)

    @staticmethod
    def _is_valid_row(
        spot: object,
        strike: object,
        dte: object,
        iv: object,
        option_type: object,
    ) -> bool:
        """Prüft ob eine Zeile vollständige und gültige Daten enthält.

        Args:
            spot: Spot-Preis (kann None oder NaN sein).
            strike: Strike-Preis.
            dte: Days to Expiration.
            iv: Implizite Volatilität.
            option_type: Optionstyp.

        Returns:
            True wenn alle Werte gültig sind.
        """
        # Check for None
        if any(v is None for v in [spot, strike, dte, iv, option_type]):
            return False

        # Check for NaN in numeric fields
        try:
            if math.isnan(float(spot)) or math.isnan(float(strike)):
                return False
            if math.isnan(float(dte)) or math.isnan(float(iv)):
                return False
        except (TypeError, ValueError):
            return False

        # Check positive values
        try:
            if float(spot) <= 0 or float(strike) <= 0:
                return False
            if float(dte) <= 0 or float(iv) <= 0:
                return False
        except (TypeError, ValueError):
            return False

        # Check option_type
        if not isinstance(option_type, str):
            return False
        if option_type.lower() not in ("call", "put"):
            return False

        return True
