"""Backtesting-Simulation für Stillhalter-Strategien.

Simuliert Strategien auf historischen Optionsketten mit Berücksichtigung
von Slippage und Transaktionsgebühren. Ergebnisse sind deterministisch.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from backtesting.metrics import calculate_metrics


@dataclass
class BacktestConfig:
    """Konfiguration für einen Backtest.

    Attributes:
        strategy_type: Strategietyp (z.B. 'covered_call', 'cash_secured_put').
        start_date: Startdatum im Format 'YYYY-MM-DD'.
        end_date: Enddatum im Format 'YYYY-MM-DD'.
        initial_capital: Anfangskapital in USD.
        slippage_pct: Slippage als Dezimalzahl (z.B. 0.001 = 0.1%).
        commission_per_contract: Gebühr pro Kontrakt in USD.
        enable_rolling: Ob Rolling-Strategien aktiviert sind.
    """

    strategy_type: str
    start_date: str
    end_date: str
    initial_capital: float
    slippage_pct: float = 0.001
    commission_per_contract: float = 0.65
    enable_rolling: bool = True


@dataclass
class BacktestResult:
    """Ergebnis eines Backtests.

    Attributes:
        cagr: Compound Annual Growth Rate.
        sharpe_ratio: Sharpe Ratio (annualisiert).
        max_drawdown: Maximaler Drawdown (negativ, z.B. -0.15).
        win_rate: Gewinnrate in Prozent (0-100).
        profit_factor: Verhältnis Bruttogewinn / Bruttoverlust.
        equity_curve: Zeitreihe des Portfoliowerts.
        trades: DataFrame mit allen simulierten Trades.
    """

    cagr: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    profit_factor: float
    equity_curve: pd.Series
    trades: pd.DataFrame


class BacktestingEngine:
    """Backtesting-Simulation für Stillhalter-Strategien.

    Simuliert den Handel auf historischen Daten unter Berücksichtigung
    von Slippage und Transaktionsgebühren. Alle Berechnungen sind
    deterministisch (gleiche Eingaben → gleiche Ergebnisse).
    """

    def __init__(self, config: BacktestConfig):
        """BacktestingEngine initialisieren.

        Args:
            config: Backtesting-Konfiguration.
        """
        self.config = config

    def run_backtest(
        self,
        historical_chains: pd.DataFrame,
        historical_prices: pd.DataFrame,
    ) -> BacktestResult:
        """Backtest durchführen.

        Simuliert die konfigurierte Strategie auf historischen Optionsketten.
        Berücksichtigt Slippage und Transaktionsgebühren.
        Ergebnisse sind reproduzierbar (deterministisch).

        Args:
            historical_chains: DataFrame mit historischen Optionsketten.
                Erwartete Spalten: date, underlying, strike, expiration,
                option_type, bid, ask, delta, dte, spot_price.
            historical_prices: DataFrame mit historischen Kursdaten.
                Erwartete Spalten: date, underlying, close.

        Returns:
            BacktestResult mit allen Metriken und der Equity Curve.
        """
        capital = self.config.initial_capital
        trades_list: list[dict] = []
        equity_values: list[float] = []
        equity_dates: list = []

        # Daten auf den konfigurierten Zeitraum filtern
        start = pd.Timestamp(self.config.start_date)
        end = pd.Timestamp(self.config.end_date)

        historical_chains = historical_chains.copy()
        historical_prices = historical_prices.copy()

        # Sicherstellen, dass date-Spalten als Timestamp vorliegen
        if "date" in historical_chains.columns:
            historical_chains["date"] = pd.to_datetime(historical_chains["date"])
        if "date" in historical_prices.columns:
            historical_prices["date"] = pd.to_datetime(historical_prices["date"])

        chains_filtered = historical_chains[
            (historical_chains["date"] >= start) & (historical_chains["date"] <= end)
        ]
        prices_filtered = historical_prices[
            (historical_prices["date"] >= start) & (historical_prices["date"] <= end)
        ]

        # Handelstage ermitteln (sortiert)
        trading_days = sorted(prices_filtered["date"].unique())

        # Aktive Position tracken
        active_position: Optional[dict] = None

        for day in trading_days:
            day_ts = pd.Timestamp(day)

            # Aktuellen Portfoliowert berechnen
            current_value = capital
            if active_position is not None:
                current_value = capital + self._position_value(
                    active_position, day_ts, prices_filtered
                )

            equity_values.append(current_value)
            equity_dates.append(day_ts)

            # Prüfen ob aktive Position ausläuft oder gerollt werden muss
            if active_position is not None:
                expiration = pd.Timestamp(active_position["expiration"])

                if day_ts >= expiration:
                    # Position schließen
                    trade_result = self._close_position(
                        active_position, day_ts, prices_filtered
                    )
                    capital += trade_result["pnl"]
                    trades_list.append(trade_result)
                    active_position = None

                elif self.config.enable_rolling and active_position.get("dte_remaining", 999) <= 5:
                    # Rolling prüfen: wenn ITM und nahe am Verfall
                    day_chains = chains_filtered[chains_filtered["date"] == day_ts]
                    if not day_chains.empty:
                        spot = self._get_spot_price(
                            active_position["underlying"], day_ts, prices_filtered
                        )
                        if self._is_itm(active_position, spot):
                            roll_result = self.simulate_rolling(
                                active_position, day_chains
                            )
                            if roll_result.get("rolled", False):
                                # Alten Trade schließen
                                trade_result = self._close_position(
                                    active_position, day_ts, prices_filtered
                                )
                                capital += trade_result["pnl"]
                                trades_list.append(trade_result)
                                # Neue Position eröffnen
                                active_position = roll_result["new_position"]
                                capital -= self._entry_cost(active_position)

            # Neue Position eröffnen wenn keine aktive vorhanden
            if active_position is None:
                day_chains = chains_filtered[chains_filtered["date"] == day_ts]
                if not day_chains.empty:
                    new_position = self._find_entry(day_chains, day_ts, prices_filtered)
                    if new_position is not None:
                        active_position = new_position
                        capital -= self._entry_cost(active_position)

            # DTE aktualisieren
            if active_position is not None:
                exp = pd.Timestamp(active_position["expiration"])
                active_position["dte_remaining"] = max(0, (exp - day_ts).days)

        # Equity Curve erstellen
        equity_curve = pd.Series(
            data=equity_values,
            index=pd.DatetimeIndex(equity_dates),
            name="portfolio_value",
        )

        # Trades DataFrame erstellen
        if trades_list:
            trades_df = pd.DataFrame(trades_list)
        else:
            trades_df = pd.DataFrame(columns=["entry_date", "exit_date", "underlying",
                                               "strike", "option_type", "premium",
                                               "exit_price", "pnl", "commission"])

        # Metriken berechnen
        metrics = calculate_metrics(equity_curve, trades_df)

        return BacktestResult(
            cagr=metrics["cagr"],
            sharpe_ratio=metrics["sharpe_ratio"],
            max_drawdown=metrics["max_drawdown"],
            win_rate=metrics["win_rate"],
            profit_factor=metrics["profit_factor"],
            equity_curve=equity_curve,
            trades=trades_df,
        )

    def simulate_rolling(
        self, position: dict, next_chain: pd.DataFrame
    ) -> dict:
        """Rolling-Strategie simulieren (Option auf nächsten Verfall rollen).

        Wenn eine Option ITM ist und nahe am Verfall, wird sie auf den
        nächsten verfügbaren Verfall gerollt.

        Args:
            position: Aktuelle Position als Dictionary mit Feldern:
                underlying, strike, option_type, expiration, premium, entry_date.
            next_chain: Verfügbare Optionskette für den nächsten Verfall.

        Returns:
            Dictionary mit:
            - rolled: bool, ob das Rolling erfolgreich war
            - new_position: dict mit der neuen Position (wenn rolled=True)
            - roll_credit: float, Netto-Kredit/Debit des Rollings
        """
        option_type = position.get("option_type", "put")
        underlying = position.get("underlying")

        # Optionen des gleichen Typs und Underlyings filtern
        candidates = next_chain[
            (next_chain["option_type"] == option_type)
        ]

        if "underlying" in next_chain.columns and underlying:
            candidates = candidates[candidates["underlying"] == underlying]

        # Nur Optionen mit längerem DTE wählen
        if "dte" in candidates.columns:
            candidates = candidates[candidates["dte"] > 10]

        if candidates.empty:
            return {"rolled": False, "new_position": None, "roll_credit": 0.0}

        # Nächsten Verfall mit ähnlichem Strike wählen
        current_strike = position.get("strike", 0)
        candidates = candidates.copy()
        candidates["strike_diff"] = abs(candidates["strike"] - current_strike)
        best_candidate = candidates.sort_values("strike_diff").iloc[0]

        # Slippage auf den neuen Preis anwenden
        new_premium = self._apply_slippage(
            float(best_candidate.get("bid", 0)), is_sell=True
        )

        # Kommission für das Rolling (Schließen + Öffnen = 2 Kontrakte)
        commission = self.config.commission_per_contract * 2

        new_position = {
            "underlying": underlying,
            "strike": float(best_candidate["strike"]),
            "option_type": option_type,
            "expiration": best_candidate.get("expiration", position["expiration"]),
            "premium": new_premium,
            "entry_date": position.get("entry_date"),
            "dte_remaining": int(best_candidate.get("dte", 30)),
            "commission": commission,
        }

        roll_credit = new_premium - commission

        return {
            "rolled": True,
            "new_position": new_position,
            "roll_credit": roll_credit,
        }

    def calculate_metrics(
        self, equity_curve: pd.Series, trades: pd.DataFrame
    ) -> dict:
        """Performance-Metriken berechnen.

        Delegiert an backtesting.metrics.calculate_metrics().

        Args:
            equity_curve: Zeitreihe des Portfoliowerts.
            trades: DataFrame mit abgeschlossenen Trades.

        Returns:
            Dictionary mit CAGR, Sharpe Ratio, Max Drawdown, Win Rate, Profit Factor.
        """
        return calculate_metrics(equity_curve, trades)

    def _find_entry(
        self,
        day_chains: pd.DataFrame,
        day: pd.Timestamp,
        prices: pd.DataFrame,
    ) -> Optional[dict]:
        """Einstiegspunkt für eine neue Position finden.

        Filtert die Optionskette basierend auf dem Strategietyp.

        Args:
            day_chains: Optionskette für den aktuellen Tag.
            day: Aktuelles Datum.
            prices: Historische Preisdaten.

        Returns:
            Position-Dictionary oder None wenn kein passender Einstieg gefunden.
        """
        strategy = self.config.strategy_type

        # Basisfilter je nach Strategie
        if strategy in ("covered_call", "cash_secured_put", "wheel"):
            option_type = "call" if strategy == "covered_call" else "put"
        elif strategy == "iron_condor":
            option_type = "put"  # Vereinfacht: Short Put Seite
        else:
            option_type = "put"

        candidates = day_chains[day_chains["option_type"] == option_type].copy()

        # DTE-Filter: 20-45 Tage
        if "dte" in candidates.columns:
            candidates = candidates[
                (candidates["dte"] >= 20) & (candidates["dte"] <= 45)
            ]

        # Delta-Filter
        if "delta" in candidates.columns:
            candidates = candidates[
                (candidates["delta"].abs() >= 0.10)
                & (candidates["delta"].abs() <= 0.30)
            ]

        if candidates.empty:
            return None

        # Besten Kandidaten wählen (höchste Prämie)
        if "bid" in candidates.columns:
            best = candidates.sort_values("bid", ascending=False).iloc[0]
        else:
            best = candidates.iloc[0]

        premium = self._apply_slippage(float(best.get("bid", 0)), is_sell=True)

        underlying = best.get("underlying", "UNKNOWN")

        position = {
            "underlying": underlying,
            "strike": float(best["strike"]),
            "option_type": option_type,
            "expiration": best.get("expiration"),
            "premium": premium,
            "entry_date": day,
            "dte_remaining": int(best.get("dte", 30)),
            "commission": self.config.commission_per_contract,
        }

        return position

    def _apply_slippage(self, price: float, is_sell: bool = True) -> float:
        """Slippage auf einen Preis anwenden.

        Bei Verkauf (Prämie erhalten): Preis wird um Slippage reduziert.
        Bei Kauf (Position schließen): Preis wird um Slippage erhöht.

        Args:
            price: Originalpreis.
            is_sell: True wenn verkauft wird (Prämie erhalten).

        Returns:
            Preis nach Slippage.
        """
        if is_sell:
            return price * (1 - self.config.slippage_pct)
        else:
            return price * (1 + self.config.slippage_pct)

    def _entry_cost(self, position: dict) -> float:
        """Kosten für den Einstieg berechnen (nur Kommission, da Prämie erhalten wird).

        Bei Stillhalter-Strategien erhalten wir Prämie, zahlen aber Kommission.
        Der Netto-Effekt auf das Kapital ist: -commission + premium.
        Wir geben hier nur die Kommission zurück (Prämie wird separat verbucht).

        Returns:
            Netto-Kosten (negativ = Zufluss). Hier: commission - premium.
        """
        commission = position.get("commission", self.config.commission_per_contract)
        premium = position.get("premium", 0)
        # Prämie * 100 (1 Kontrakt = 100 Aktien), minus Kommission
        # Netto: wir erhalten premium*100 - commission
        # Kapitalveränderung: -(commission - premium*100) = premium*100 - commission
        # Rückgabe als Kosten (wird von capital abgezogen):
        return commission - premium * 100

    def _close_position(
        self, position: dict, day: pd.Timestamp, prices: pd.DataFrame
    ) -> dict:
        """Position schließen und Trade-Ergebnis berechnen.

        Args:
            position: Aktive Position.
            day: Schließungsdatum.
            prices: Historische Preisdaten.

        Returns:
            Trade-Dictionary mit pnl und Details.
        """
        underlying = position.get("underlying", "UNKNOWN")
        spot = self._get_spot_price(underlying, day, prices)
        strike = position.get("strike", 0)
        option_type = position.get("option_type", "put")
        premium = position.get("premium", 0)

        # Intrinsischer Wert bei Verfall berechnen
        if option_type == "put":
            intrinsic = max(0, strike - spot)
        else:  # call
            intrinsic = max(0, spot - strike)

        # PnL: erhaltene Prämie - intrinsischer Wert (pro Aktie), * 100 Aktien
        # Minus Kommission für Schließung
        close_commission = self.config.commission_per_contract
        pnl = (premium - intrinsic) * 100 - close_commission - position.get("commission", 0)

        return {
            "entry_date": position.get("entry_date"),
            "exit_date": day,
            "underlying": underlying,
            "strike": strike,
            "option_type": option_type,
            "premium": premium,
            "exit_price": intrinsic,
            "pnl": pnl,
            "commission": close_commission + position.get("commission", 0),
        }

    def _position_value(
        self, position: dict, day: pd.Timestamp, prices: pd.DataFrame
    ) -> float:
        """Aktuellen Wert einer offenen Position berechnen (unrealisierter PnL).

        Args:
            position: Aktive Position.
            day: Aktuelles Datum.
            prices: Historische Preisdaten.

        Returns:
            Unrealisierter PnL der Position.
        """
        underlying = position.get("underlying", "UNKNOWN")
        spot = self._get_spot_price(underlying, day, prices)
        strike = position.get("strike", 0)
        option_type = position.get("option_type", "put")
        premium = position.get("premium", 0)

        # Geschätzter aktueller Optionswert (vereinfacht: intrinsischer Wert)
        if option_type == "put":
            intrinsic = max(0, strike - spot)
        else:
            intrinsic = max(0, spot - strike)

        # Unrealisierter PnL: Prämie erhalten - aktueller Wert
        unrealized_pnl = (premium - intrinsic) * 100
        return unrealized_pnl

    def _get_spot_price(
        self, underlying: str, day: pd.Timestamp, prices: pd.DataFrame
    ) -> float:
        """Spot-Preis für ein Underlying an einem bestimmten Tag abrufen.

        Args:
            underlying: Ticker-Symbol.
            day: Datum.
            prices: Historische Preisdaten.

        Returns:
            Schlusskurs oder letzter verfügbarer Kurs.
        """
        day_prices = prices[
            (prices["date"] == day) & (prices["underlying"] == underlying)
        ]

        if not day_prices.empty:
            return float(day_prices["close"].iloc[0])

        # Fallback: letzter verfügbarer Kurs vor dem Tag
        prior_prices = prices[
            (prices["date"] <= day) & (prices["underlying"] == underlying)
        ].sort_values("date", ascending=False)

        if not prior_prices.empty:
            return float(prior_prices["close"].iloc[0])

        return 0.0

    def _is_itm(self, position: dict, spot: float) -> bool:
        """Prüfen ob eine Position In-The-Money ist.

        Args:
            position: Position-Dictionary.
            spot: Aktueller Spot-Preis.

        Returns:
            True wenn ITM.
        """
        strike = position.get("strike", 0)
        option_type = position.get("option_type", "put")

        if option_type == "put":
            return spot < strike
        else:  # call
            return spot > strike
