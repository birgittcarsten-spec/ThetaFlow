"""Probability Engine - Statistische Wahrscheinlichkeitsberechnung für Optionsstrategien.

Berechnet Probability of Profit, Expected Value und Probability OTM
basierend auf log-normaler Verteilung des Underlyings und der aktuellen
impliziten Volatilität.
"""

import logging
import math
from dataclasses import dataclass

from scipy.stats import norm

from utils.validators import validate_option_params

logger = logging.getLogger("probability_engine")


@dataclass
class ProbabilityResult:
    """Ergebnis der Wahrscheinlichkeitsberechnung.

    Attributes:
        probability_of_profit: Wahrscheinlichkeit eines profitablen Trades (0.0 - 1.0).
        expected_value: Erwartungswert des Trades in USD.
        probability_otm: Wahrscheinlichkeit, dass die Option Out-of-the-Money verfällt.
    """

    probability_of_profit: float  # 0.0 - 1.0
    expected_value: float  # in USD
    probability_otm: float  # Wahrscheinlichkeit Out-of-the-Money


class ProbabilityEngine:
    """Statistische Wahrscheinlichkeitsberechnung für Stillhalter-Strategien.

    Verwendet die log-normale Verteilung des Underlyings zur Berechnung
    von Gewinnwahrscheinlichkeiten und Erwartungswerten.

    Args:
        risk_free_rate: Risikofreier Zinssatz (annualisiert, z.B. 0.05 für 5%).
    """

    def __init__(self, risk_free_rate: float = 0.05):
        self.risk_free_rate = risk_free_rate

    def calculate_probability_of_profit(
        self,
        spot: float,
        strike: float,
        dte: int,
        iv: float,
        option_type: str,
        premium: float,
    ) -> float:
        """Wahrscheinlichkeit berechnen, dass der Trade profitabel ist.

        Basiert auf log-normaler Verteilung des Underlyings.
        Für Short Put: P(Profit) = P(S_T > K - premium)
        Für Short Call: P(Profit) = P(S_T < K + premium)

        Args:
            spot: Aktueller Kurs des Underlyings.
            strike: Ausübungspreis der Option.
            dte: Days to Expiration (Restlaufzeit in Tagen).
            iv: Implizite Volatilität (als Dezimalzahl, z.B. 0.25 für 25%).
            option_type: "call" oder "put".
            premium: Erhaltene Prämie in USD.

        Returns:
            Wahrscheinlichkeit als Dezimalzahl (0.00 - 1.00), gerundet auf 2 Dezimalstellen.
            NaN bei ungültigen Parametern.
        """
        if not self._validate_inputs(spot, strike, dte, iv, option_type, premium):
            return float("nan")

        t = dte / 365.0
        sigma = iv
        r = self.risk_free_rate
        option_type_lower = option_type.lower()

        if option_type_lower == "put":
            # Short Put: Profit when S_T > K - premium (breakeven)
            breakeven = strike - premium
            if breakeven <= 0:
                # Breakeven at or below zero means always profitable
                return 1.0
            # P(S_T > breakeven) = N(d2) where d2 uses breakeven as strike
            d2 = self._calculate_d2(spot, breakeven, t, r, sigma)
            probability = norm.cdf(d2)
        else:
            # Short Call: Profit when S_T < K + premium (breakeven)
            breakeven = strike + premium
            # P(S_T < breakeven) = N(-d2) where d2 uses breakeven as strike
            # Actually: P(S_T < breakeven) = 1 - P(S_T > breakeven) = 1 - N(d2)
            # Or equivalently: N(-d2)
            d2 = self._calculate_d2(spot, breakeven, t, r, sigma)
            probability = norm.cdf(-d2)

        return round(probability, 2)

    def calculate_expected_value(
        self,
        probability_of_profit: float,
        premium: float,
        max_loss: float,
    ) -> float:
        """Expected Value berechnen.

        EV = P(Profit) × Prämie − (1 − P(Profit)) × Max Verlust

        Args:
            probability_of_profit: Gewinnwahrscheinlichkeit (0.0 - 1.0).
            premium: Erhaltene Prämie in USD.
            max_loss: Maximaler Verlust in USD (positiver Wert).

        Returns:
            Expected Value in USD, gerundet auf 2 Dezimalstellen.
            NaN bei ungültigen Parametern.
        """
        if not self._validate_ev_inputs(probability_of_profit, premium, max_loss):
            return float("nan")

        ev = probability_of_profit * premium - (1.0 - probability_of_profit) * max_loss
        return round(ev, 2)

    def calculate_probability_otm(
        self,
        spot: float,
        strike: float,
        dte: int,
        iv: float,
        option_type: str,
    ) -> float:
        """Wahrscheinlichkeit berechnen, dass die Option OTM verfällt.

        Für Put: P(OTM) = P(S_T > K) = N(d2)
        Für Call: P(OTM) = P(S_T < K) = N(-d2)

        Args:
            spot: Aktueller Kurs des Underlyings.
            strike: Ausübungspreis der Option.
            dte: Days to Expiration (Restlaufzeit in Tagen).
            iv: Implizite Volatilität (als Dezimalzahl, z.B. 0.25 für 25%).
            option_type: "call" oder "put".

        Returns:
            Wahrscheinlichkeit als Dezimalzahl (0.00 - 1.00), gerundet auf 2 Dezimalstellen.
            NaN bei ungültigen Parametern.
        """
        if not self._validate_inputs_basic(spot, strike, dte, iv, option_type):
            return float("nan")

        t = dte / 365.0
        sigma = iv
        r = self.risk_free_rate
        option_type_lower = option_type.lower()

        d2 = self._calculate_d2(spot, strike, t, r, sigma)

        if option_type_lower == "put":
            # Put is OTM when S_T > K
            probability = norm.cdf(d2)
        else:
            # Call is OTM when S_T < K
            probability = norm.cdf(-d2)

        return round(probability, 2)

    def _calculate_d2(
        self, spot: float, strike: float, t: float, r: float, sigma: float
    ) -> float:
        """d2-Parameter für die log-normale Verteilung berechnen.

        d2 = (ln(S/K) + (r - σ²/2) * T) / (σ * √T)

        Args:
            spot: Aktueller Kurs (S).
            strike: Ausübungspreis (K).
            t: Zeit bis Verfall in Jahren (T).
            r: Risikofreier Zinssatz.
            sigma: Implizite Volatilität (σ).

        Returns:
            d2-Wert.
        """
        return (math.log(spot / strike) + (r - sigma**2 / 2.0) * t) / (
            sigma * math.sqrt(t)
        )

    def _validate_inputs(
        self,
        spot: float,
        strike: float,
        dte: int,
        iv: float,
        option_type: str,
        premium: float,
    ) -> bool:
        """Eingabeparameter für Probability of Profit validieren.

        Args:
            spot: Aktueller Kurs des Underlyings.
            strike: Ausübungspreis.
            dte: Days to Expiration.
            iv: Implizite Volatilität.
            option_type: "call" oder "put".
            premium: Erhaltene Prämie.

        Returns:
            True wenn alle Parameter gültig sind.
        """
        if not self._validate_inputs_basic(spot, strike, dte, iv, option_type):
            return False

        # Premium validation
        if premium is None:
            logger.warning("premium darf nicht None sein")
            return False
        if not isinstance(premium, (int, float)):
            logger.warning("premium muss eine Zahl sein, erhalten: %s", type(premium).__name__)
            return False
        if math.isnan(premium) or math.isinf(premium):
            logger.warning("premium darf nicht NaN oder Inf sein")
            return False
        if premium < 0:
            logger.warning("premium muss >= 0 sein, erhalten: %s", premium)
            return False

        return True

    def _validate_inputs_basic(
        self,
        spot: float,
        strike: float,
        dte: int,
        iv: float,
        option_type: str,
    ) -> bool:
        """Basis-Eingabeparameter validieren.

        Args:
            spot: Aktueller Kurs des Underlyings.
            strike: Ausübungspreis.
            dte: Days to Expiration.
            iv: Implizite Volatilität.
            option_type: "call" oder "put".

        Returns:
            True wenn alle Parameter gültig sind.
        """
        validation = validate_option_params(spot, strike, dte, iv, option_type)
        if not validation.is_valid:
            logger.warning(
                "Ungültige Optionsparameter: %s", "; ".join(validation.errors)
            )
            return False
        return True

    def _validate_ev_inputs(
        self,
        probability_of_profit: float,
        premium: float,
        max_loss: float,
    ) -> bool:
        """Eingabeparameter für Expected Value validieren.

        Args:
            probability_of_profit: Gewinnwahrscheinlichkeit (0.0 - 1.0).
            premium: Erhaltene Prämie.
            max_loss: Maximaler Verlust.

        Returns:
            True wenn alle Parameter gültig sind.
        """
        # Validate probability_of_profit
        if probability_of_profit is None:
            logger.warning("probability_of_profit darf nicht None sein")
            return False
        if not isinstance(probability_of_profit, (int, float)):
            logger.warning(
                "probability_of_profit muss eine Zahl sein, erhalten: %s",
                type(probability_of_profit).__name__,
            )
            return False
        if math.isnan(probability_of_profit) or math.isinf(probability_of_profit):
            logger.warning("probability_of_profit darf nicht NaN oder Inf sein")
            return False
        if probability_of_profit < 0.0 or probability_of_profit > 1.0:
            logger.warning(
                "probability_of_profit muss zwischen 0.0 und 1.0 liegen, erhalten: %s",
                probability_of_profit,
            )
            return False

        # Validate premium
        if premium is None:
            logger.warning("premium darf nicht None sein")
            return False
        if not isinstance(premium, (int, float)):
            logger.warning("premium muss eine Zahl sein, erhalten: %s", type(premium).__name__)
            return False
        if math.isnan(premium) or math.isinf(premium):
            logger.warning("premium darf nicht NaN oder Inf sein")
            return False
        if premium < 0:
            logger.warning("premium muss >= 0 sein, erhalten: %s", premium)
            return False

        # Validate max_loss
        if max_loss is None:
            logger.warning("max_loss darf nicht None sein")
            return False
        if not isinstance(max_loss, (int, float)):
            logger.warning("max_loss muss eine Zahl sein, erhalten: %s", type(max_loss).__name__)
            return False
        if math.isnan(max_loss) or math.isinf(max_loss):
            logger.warning("max_loss darf nicht NaN oder Inf sein")
            return False
        if max_loss < 0:
            logger.warning("max_loss muss >= 0 sein, erhalten: %s", max_loss)
            return False

        return True
