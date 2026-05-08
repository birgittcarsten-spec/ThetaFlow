"""Datenmodell für Optionskontrakte.

Repräsentiert einen einzelnen Optionskontrakt aus einer Option Chain
mit allen relevanten Marktdaten und berechneten Greeks.
"""

from dataclasses import dataclass
from datetime import date
from typing import Optional


@dataclass
class OptionContract:
    """Ein einzelner Optionskontrakt aus der Option Chain.

    Enthält alle Felder gemäß dem Option Chain DataFrame Schema:
    Marktdaten (Bid/Ask/Last/Volume/OI), Restlaufzeit und
    optional berechnete Greeks (nach Anreicherung durch die Greeks Engine).

    Attributes:
        underlying: Ticker-Symbol des Basiswerts (z.B. "AAPL").
        strike: Ausübungspreis.
        expiration: Verfallsdatum.
        option_type: "call" oder "put".
        bid: Geldkurs.
        ask: Briefkurs.
        last: Letzter Handelspreis.
        volume: Handelsvolumen.
        open_interest: Open Interest.
        dte: Days to Expiration (Restlaufzeit in Tagen).
        iv: Implizite Volatilität (optional, nach Berechnung).
        delta: Delta (optional, nach Greeks-Berechnung).
        gamma: Gamma (optional, nach Greeks-Berechnung).
        theta: Theta (optional, nach Greeks-Berechnung).
        vega: Vega (optional, nach Greeks-Berechnung).
        rho: Rho (optional, nach Greeks-Berechnung).
    """

    underlying: str
    strike: float
    expiration: date
    option_type: str  # "call" oder "put"
    bid: float
    ask: float
    last: float
    volume: int
    open_interest: int
    dte: int
    iv: Optional[float] = None
    delta: Optional[float] = None
    gamma: Optional[float] = None
    theta: Optional[float] = None
    vega: Optional[float] = None
    rho: Optional[float] = None
