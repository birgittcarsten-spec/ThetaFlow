"""Datenmodell für Portfolio-Positionen.

Repräsentiert eine einzelne Position im Portfolio des Traders,
inklusive P&L-Berechnung und Status-Tracking.
"""

from dataclasses import dataclass
from datetime import date


@dataclass
class PortfolioPosition:
    """Eine einzelne Position im Portfolio.

    Attributes:
        underlying: Ticker-Symbol des Basiswerts.
        strategy_type: Strategietyp (z.B. "covered_call", "cash_secured_put").
        entry_date: Eröffnungsdatum der Position.
        strike: Ausübungspreis.
        expiration: Verfallsdatum der Option.
        premium_received: Erhaltene Prämie bei Eröffnung.
        current_value: Aktueller Wert der Position.
        pnl: Gewinn/Verlust in USD.
        pnl_pct: Gewinn/Verlust in Prozent.
        status: Positionsstatus - "open", "closed" oder "rolled".
    """

    underlying: str
    strategy_type: str
    entry_date: date
    strike: float
    expiration: date
    premium_received: float
    current_value: float
    pnl: float
    pnl_pct: float
    status: str  # "open", "closed", "rolled"
