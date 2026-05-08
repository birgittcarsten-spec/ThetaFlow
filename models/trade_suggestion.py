"""Datenmodell für Handelsvorschläge.

Repräsentiert einen konkreten Handelsvorschlag, der von der Strategy Engine
generiert und optional von der AI Ranking Engine bewertet wurde.
"""

from dataclasses import dataclass
from datetime import date
from typing import Optional


@dataclass
class TradeSuggestion:
    """Ein konkreter Handelsvorschlag mit allen relevanten Kennzahlen.

    Wird von der Strategy Engine erzeugt und enthält alle Informationen,
    die für eine Handelsentscheidung benötigt werden.

    Attributes:
        underlying: Ticker-Symbol des Basiswerts.
        strike: Ausübungspreis.
        expiration: Verfallsdatum.
        option_type: "call" oder "put".
        strategy_type: Strategietyp (z.B. "covered_call", "cash_secured_put").
        premium_bid: Prämie (Bid-Preis).
        delta: Delta des Kontrakts.
        iv_rank: IV Rank des Underlyings (0-100).
        dte: Restlaufzeit in Tagen.
        probability_of_profit: Gewinnwahrscheinlichkeit (0.0-1.0).
        expected_value: Erwartungswert in USD.
        combined_score: Kombinierter Score aus Prämie, Wahrscheinlichkeit und Risiko.
        ai_score: AI-Ranking-Score (0-100), optional bis AI-Bewertung erfolgt.
        ai_reasoning: Textuelle Begründung des AI-Rankings, optional.
    """

    underlying: str
    strike: float
    expiration: date
    option_type: str  # "call" oder "put"
    strategy_type: str
    premium_bid: float
    delta: float
    iv_rank: float
    dte: int
    probability_of_profit: float
    expected_value: float
    combined_score: float
    ai_score: Optional[float] = None
    ai_reasoning: Optional[str] = None
