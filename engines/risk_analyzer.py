"""Risk Analyzer - Berechnung von Risikokennzahlen für Portfolio und Trades.

Berechnet Max Drawdown, Value at Risk (VaR), Conditional VaR (CVaR),
Margin Usage und Portfolio Exposure. Generiert Warnungen bei
Schwellenwertüberschreitungen.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from models.trade_suggestion import TradeSuggestion

logger = logging.getLogger("risk_analyzer")


@dataclass
class RiskMetrics:
    """Risikokennzahlen für ein Portfolio.

    Attributes:
        max_drawdown: Maximaler Drawdown in Prozent (0.0 bis 1.0).
        var_95: Value at Risk bei 95% Konfidenz (als positiver Verlustwert).
        cvar_95: Conditional VaR bei 95% Konfidenz (als positiver Verlustwert).
        margin_usage: Margin-Auslastung in Prozent (0.0 bis 1.0).
        portfolio_exposure: Gesamtexposure in USD.
    """

    max_drawdown: float
    var_95: float
    cvar_95: float
    margin_usage: float
    portfolio_exposure: float


@dataclass
class RiskWarning:
    """Risikowarnung bei Schwellenwertüberschreitung.

    Attributes:
        metric: Name der betroffenen Kennzahl.
        current_value: Aktueller Wert der Kennzahl.
        threshold: Konfigurierter Schwellenwert.
        message: Beschreibende Warnmeldung.
    """

    metric: str
    current_value: float
    threshold: float
    message: str


class RiskAnalyzer:
    """Portfolio-Risikoanalyse.

    Berechnet Risikokennzahlen für das Gesamtportfolio und simuliert
    die Auswirkung neuer Trades. Generiert Warnungen bei Überschreitung
    konfigurierbarer Schwellenwerte.

    Args:
        config: Dictionary mit Risiko-Konfiguration.
            - margin_threshold: Schwellenwert für Margin-Warnung (Standard: 0.80).
            - var_threshold: Schwellenwert für VaR-Warnung (Standard: 0.05).
            - total_margin: Gesamte verfügbare Margin in USD (Standard: 100000).
    """

    def __init__(self, config: dict):
        self.margin_threshold = config.get("margin_threshold", 0.80)
        self.var_threshold = config.get("var_threshold", 0.05)
        self.total_margin = config.get("total_margin", 100_000.0)

    def calculate_risk_metrics(
        self, portfolio: pd.DataFrame, market_data: pd.DataFrame
    ) -> RiskMetrics:
        """Risikokennzahlen für das Gesamtportfolio berechnen.

        Args:
            portfolio: DataFrame mit Portfolio-Positionen.
                Erwartete Spalten: underlying, strategy_type, entry_date, strike,
                expiration, premium_received, current_value, pnl, pnl_pct, status.
            market_data: DataFrame mit historischen Marktdaten.
                Erwartete Spalten: date, close (oder returns).

        Returns:
            RiskMetrics mit allen fünf Risikokennzahlen.
        """
        # Berechne Returns aus Marktdaten
        returns = self._extract_returns(market_data)

        # Max Drawdown berechnen
        max_drawdown = self._calculate_max_drawdown(market_data)

        # VaR und CVaR berechnen
        var_95 = self.calculate_var(returns, confidence=0.95)
        cvar_95 = self.calculate_cvar(returns, confidence=0.95)

        # Margin Usage berechnen
        margin_usage = self._calculate_margin_usage(portfolio)

        # Portfolio Exposure berechnen
        portfolio_exposure = self._calculate_portfolio_exposure(portfolio)

        return RiskMetrics(
            max_drawdown=max_drawdown,
            var_95=var_95,
            cvar_95=cvar_95,
            margin_usage=margin_usage,
            portfolio_exposure=portfolio_exposure,
        )

    def simulate_trade_impact(
        self,
        current_metrics: RiskMetrics,
        new_trade: TradeSuggestion,
        portfolio: pd.DataFrame,
    ) -> RiskMetrics:
        """Auswirkung eines neuen Trades auf das Portfolio-Risiko simulieren.

        Simuliert, wie sich die Risikokennzahlen ändern würden, wenn der
        vorgeschlagene Trade zum Portfolio hinzugefügt wird.

        Args:
            current_metrics: Aktuelle Risikokennzahlen des Portfolios.
            new_trade: Der zu simulierende Handelsvorschlag.
            portfolio: Aktuelles Portfolio als DataFrame.

        Returns:
            RiskMetrics mit simulierten Kennzahlen nach dem Trade.
        """
        # Berechne zusätzliche Exposure durch den neuen Trade
        trade_exposure = new_trade.strike * 100  # 1 Kontrakt = 100 Aktien

        # Neue Portfolio Exposure
        new_exposure = current_metrics.portfolio_exposure + trade_exposure

        # Neue Margin Usage (Prämie reduziert Margin-Bedarf leicht)
        margin_for_trade = self._estimate_margin_requirement(new_trade)
        current_margin_used = current_metrics.margin_usage * self.total_margin
        new_margin_used = current_margin_used + margin_for_trade
        new_margin_usage = min(new_margin_used / self.total_margin, 1.0)

        # VaR und CVaR skalieren proportional zur Exposure-Änderung
        if current_metrics.portfolio_exposure > 0:
            exposure_ratio = new_exposure / current_metrics.portfolio_exposure
        else:
            exposure_ratio = 1.0

        new_var = current_metrics.var_95 * exposure_ratio
        new_cvar = current_metrics.cvar_95 * exposure_ratio

        # Max Drawdown bleibt historisch, wird nicht durch einen einzelnen Trade geändert
        new_max_drawdown = current_metrics.max_drawdown

        return RiskMetrics(
            max_drawdown=new_max_drawdown,
            var_95=new_var,
            cvar_95=new_cvar,
            margin_usage=new_margin_usage,
            portfolio_exposure=new_exposure,
        )

    def check_thresholds(self, metrics: RiskMetrics) -> list[RiskWarning]:
        """Schwellenwerte prüfen und Warnungen generieren.

        Prüft Margin Usage und VaR gegen konfigurierte Schwellenwerte.
        Generiert eine RiskWarning für jede Überschreitung.

        Args:
            metrics: Aktuelle Risikokennzahlen.

        Returns:
            Liste von RiskWarning-Objekten (leer wenn keine Überschreitung).
        """
        warnings: list[RiskWarning] = []

        # Margin Usage prüfen
        if metrics.margin_usage > self.margin_threshold:
            warnings.append(
                RiskWarning(
                    metric="margin_usage",
                    current_value=metrics.margin_usage,
                    threshold=self.margin_threshold,
                    message=(
                        f"Margin-Auslastung ({metrics.margin_usage:.1%}) "
                        f"überschreitet Schwellenwert ({self.margin_threshold:.1%})"
                    ),
                )
            )

        # VaR prüfen
        if metrics.var_95 > self.var_threshold:
            warnings.append(
                RiskWarning(
                    metric="var_95",
                    current_value=metrics.var_95,
                    threshold=self.var_threshold,
                    message=(
                        f"Value at Risk ({metrics.var_95:.4f}) "
                        f"überschreitet Schwellenwert ({self.var_threshold:.4f})"
                    ),
                )
            )

        return warnings

    def calculate_var(
        self, returns: pd.Series, confidence: float = 0.95
    ) -> float:
        """Value at Risk berechnen (historische Methode).

        VaR ist das Quantil der Verlustverteilung bei gegebenem Konfidenzniveau.
        Bei 95% Konfidenz ist es das 5. Perzentil der Returns.

        Args:
            returns: Zeitreihe der täglichen Returns.
            confidence: Konfidenzniveau (Standard: 0.95).

        Returns:
            VaR als positiver Wert (Verlust). Gibt 0.0 zurück wenn
            keine ausreichenden Daten vorhanden sind.
        """
        if returns.empty or len(returns) < 2:
            return 0.0

        # Entferne NaN-Werte
        clean_returns = returns.dropna()
        if clean_returns.empty:
            return 0.0

        # Historische Methode: Perzentil der Returns
        alpha = 1 - confidence
        var = -float(np.percentile(clean_returns, alpha * 100))

        # VaR sollte nicht negativ sein (Verlust ist positiv)
        return max(var, 0.0)

    def calculate_cvar(
        self, returns: pd.Series, confidence: float = 0.95
    ) -> float:
        """Conditional Value at Risk berechnen (Expected Shortfall).

        CVaR ist der erwartete Verlust, gegeben dass der Verlust den VaR
        überschreitet. Berechnet als Mittelwert aller Returns unterhalb
        des VaR-Schwellenwerts.

        Args:
            returns: Zeitreihe der täglichen Returns.
            confidence: Konfidenzniveau (Standard: 0.95).

        Returns:
            CVaR als positiver Wert (Verlust). Gibt 0.0 zurück wenn
            keine ausreichenden Daten vorhanden sind.
        """
        if returns.empty or len(returns) < 2:
            return 0.0

        # Entferne NaN-Werte
        clean_returns = returns.dropna()
        if clean_returns.empty:
            return 0.0

        # Berechne VaR-Schwelle
        alpha = 1 - confidence
        var_threshold = float(np.percentile(clean_returns, alpha * 100))

        # CVaR: Mittelwert aller Returns unterhalb des VaR
        tail_returns = clean_returns[clean_returns <= var_threshold]

        if tail_returns.empty:
            # Fallback: Wenn keine Returns unter dem Schwellenwert,
            # verwende den VaR selbst
            return max(-var_threshold, 0.0)

        cvar = -float(tail_returns.mean())
        return max(cvar, 0.0)

    def _extract_returns(self, market_data: pd.DataFrame) -> pd.Series:
        """Returns aus Marktdaten extrahieren.

        Wenn eine 'returns'-Spalte vorhanden ist, wird diese verwendet.
        Andernfalls werden Returns aus der 'close'-Spalte berechnet.

        Args:
            market_data: DataFrame mit Marktdaten.

        Returns:
            Series mit täglichen Returns.
        """
        if "returns" in market_data.columns:
            return market_data["returns"].dropna()

        if "close" in market_data.columns:
            prices = market_data["close"].dropna()
            if len(prices) < 2:
                return pd.Series(dtype=float)
            returns = prices.pct_change().dropna()
            return returns

        logger.warning(
            "Marktdaten enthalten weder 'returns' noch 'close' Spalte. "
            "Verwende leere Returns."
        )
        return pd.Series(dtype=float)

    def _calculate_max_drawdown(self, market_data: pd.DataFrame) -> float:
        """Maximalen Drawdown aus Marktdaten berechnen.

        Max Drawdown = maximaler Peak-to-Trough-Rückgang im Portfoliowert.

        Args:
            market_data: DataFrame mit 'close' oder 'portfolio_value' Spalte.

        Returns:
            Max Drawdown als positiver Wert (0.0 bis 1.0).
        """
        # Verwende portfolio_value wenn vorhanden, sonst close
        if "portfolio_value" in market_data.columns:
            values = market_data["portfolio_value"].dropna()
        elif "close" in market_data.columns:
            values = market_data["close"].dropna()
        else:
            return 0.0

        if len(values) < 2:
            return 0.0

        # Berechne kumulatives Maximum (Peak)
        cumulative_max = values.cummax()

        # Drawdown = (Peak - Aktuell) / Peak
        drawdown = (cumulative_max - values) / cumulative_max

        # Maximaler Drawdown
        max_dd = float(drawdown.max())

        return max(max_dd, 0.0)

    def _calculate_margin_usage(self, portfolio: pd.DataFrame) -> float:
        """Margin-Auslastung berechnen.

        Margin Usage = aktuelle Margin-Nutzung / verfügbare Gesamtmargin.

        Args:
            portfolio: DataFrame mit Portfolio-Positionen.

        Returns:
            Margin Usage als Dezimalwert (0.0 bis 1.0).
        """
        if portfolio.empty:
            return 0.0

        # Nur offene Positionen berücksichtigen
        open_positions = portfolio[portfolio["status"] == "open"]
        if open_positions.empty:
            return 0.0

        # Margin-Bedarf: Strike * 100 * 20% als Schätzung für Stillhalter
        # (vereinfachte Berechnung, reale Margin hängt vom Broker ab)
        margin_used = (open_positions["strike"] * 100 * 0.20).sum()

        usage = margin_used / self.total_margin
        return min(float(usage), 1.0)

    def _calculate_portfolio_exposure(self, portfolio: pd.DataFrame) -> float:
        """Portfolio Exposure berechnen.

        Gesamtexposure = Summe aller Positions-Nominalwerte (Strike * 100).

        Args:
            portfolio: DataFrame mit Portfolio-Positionen.

        Returns:
            Gesamtexposure in USD.
        """
        if portfolio.empty:
            return 0.0

        # Nur offene Positionen berücksichtigen
        open_positions = portfolio[portfolio["status"] == "open"]
        if open_positions.empty:
            return 0.0

        # Nominalwert: Strike * 100 Aktien pro Kontrakt
        exposure = (open_positions["strike"] * 100).sum()
        return float(exposure)

    def _estimate_margin_requirement(self, trade: TradeSuggestion) -> float:
        """Geschätzten Margin-Bedarf für einen Trade berechnen.

        Vereinfachte Schätzung: 20% des Nominalwerts abzüglich erhaltener Prämie.

        Args:
            trade: Der zu bewertende Handelsvorschlag.

        Returns:
            Geschätzter Margin-Bedarf in USD.
        """
        notional = trade.strike * 100  # 1 Kontrakt = 100 Aktien
        margin = notional * 0.20 - trade.premium_bid * 100
        return max(margin, 0.0)
