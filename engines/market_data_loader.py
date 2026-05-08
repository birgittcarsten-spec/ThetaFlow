"""Market Data Loader - Abruf und Normalisierung von Marktdaten aus externen APIs.

Dieses Modul stellt die abstrakte Basisklasse DataSourceAdapter sowie konkrete
Implementierungen für Interactive Brokers, Finnhub und Polygon.io bereit.
Zusätzlich enthält es den MarketDataLoader, der mehrere Adapter orchestriert
und Daten in ein einheitliches Format normalisiert.
"""

import logging
import time
from abc import ABC, abstractmethod
from datetime import date, timedelta
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class DataSourceError(Exception):
    """Fehler bei der Kommunikation mit einer Datenquelle.

    Wird ausgelöst bei Verbindungsfehlern, Timeouts, ungültigen Antworten
    oder fehlenden Berechtigungen.
    """

    def __init__(self, source: str, message: str, original_error: Optional[Exception] = None):
        self.source = source
        self.original_error = original_error
        full_message = f"[{source}] {message}"
        if original_error:
            full_message += f" (Ursache: {original_error})"
        super().__init__(full_message)


class DataSourceAdapter(ABC):
    """Abstrakte Basisklasse für Datenquellen-Adapter.

    Jeder Adapter kapselt die Verbindung zu einer externen Datenquelle
    und stellt eine einheitliche Schnittstelle für den MarketDataLoader bereit.
    """

    @abstractmethod
    def connect(self) -> bool:
        """Verbindung zur Datenquelle herstellen.

        Returns:
            True wenn die Verbindung erfolgreich hergestellt wurde.

        Raises:
            DataSourceError: Bei Verbindungsfehlern.
        """
        ...

    @abstractmethod
    def get_option_chain(self, underlying: str, expiration: Optional[date] = None) -> pd.DataFrame:
        """Optionskette für ein Underlying abrufen.

        Args:
            underlying: Ticker-Symbol des Basiswerts (z.B. "AAPL").
            expiration: Optionales Verfallsdatum zur Filterung.

        Returns:
            DataFrame mit Spalten: underlying, strike, expiration, option_type,
            bid, ask, last, volume, open_interest, dte

        Raises:
            DataSourceError: Bei Abruffehlern oder ungültigen Symbolen.
        """
        ...

    @abstractmethod
    def get_stock_price(self, symbol: str) -> float:
        """Aktuellen Kurs eines Underlyings abrufen.

        Args:
            symbol: Ticker-Symbol (z.B. "AAPL").

        Returns:
            Aktueller Kurs als Float.

        Raises:
            DataSourceError: Bei Abruffehlern oder ungültigen Symbolen.
        """
        ...

    @abstractmethod
    def get_earnings_calendar(self, symbol: str) -> list[date]:
        """Earnings-Termine für ein Underlying abrufen.

        Args:
            symbol: Ticker-Symbol (z.B. "AAPL").

        Returns:
            Liste zukünftiger Earnings-Termine.

        Raises:
            DataSourceError: Bei Abruffehlern.
        """
        ...


class IBAdapter(DataSourceAdapter):
    """Interactive Brokers Adapter via ib_insync.

    Stellt Verbindung zu TWS/IB Gateway her und ruft Echtzeit-Optionsketten,
    Aktienkurse und Earnings-Kalender ab.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 7497, client_id: int = 1):
        """IBAdapter initialisieren.

        Args:
            host: TWS/Gateway Host-Adresse.
            port: TWS/Gateway Port (7497 für Paper, 7496 für Live).
            client_id: Client-ID für die IB-Verbindung.
        """
        self.host = host
        self.port = port
        self.client_id = client_id
        self._ib = None
        self._connected = False

    def connect(self) -> bool:
        """Verbindung zu Interactive Brokers TWS/Gateway herstellen.

        Returns:
            True wenn die Verbindung erfolgreich hergestellt wurde.

        Raises:
            DataSourceError: Bei Verbindungsfehlern zu TWS/Gateway.
        """
        try:
            from ib_insync import IB

            self._ib = IB()
            self._ib.connect(self.host, self.port, clientId=self.client_id)
            self._connected = True
            return True
        except Exception as e:
            self._connected = False
            raise DataSourceError(
                source="InteractiveBrokers",
                message=f"Verbindung zu TWS fehlgeschlagen ({self.host}:{self.port})",
                original_error=e,
            )

    def get_option_chain(self, underlying: str, expiration: Optional[date] = None) -> pd.DataFrame:
        """Optionskette von Interactive Brokers abrufen.

        Args:
            underlying: Ticker-Symbol des Basiswerts.
            expiration: Optionales Verfallsdatum zur Filterung.

        Returns:
            DataFrame mit normalisierter Optionskette.

        Raises:
            DataSourceError: Bei Abruffehlern oder fehlender Verbindung.
        """
        if not self._connected or self._ib is None:
            raise DataSourceError(
                source="InteractiveBrokers",
                message="Keine aktive Verbindung. Bitte zuerst connect() aufrufen.",
            )

        try:
            from ib_insync import Stock

            contract = Stock(underlying, "SMART", "USD")
            self._ib.qualifyContracts(contract)

            chains = self._ib.reqSecDefOptParams(
                contract.symbol, "", contract.secType, contract.conId
            )

            if not chains:
                return pd.DataFrame(
                    columns=[
                        "underlying", "strike", "expiration", "option_type",
                        "bid", "ask", "last", "volume", "open_interest", "dte",
                    ]
                )

            chain = chains[0]
            expirations = chain.expirations
            if expiration:
                expirations = [exp for exp in expirations if exp == expiration.strftime("%Y%m%d")]

            strikes = chain.strikes
            rows = []

            for exp in expirations:
                for strike in strikes:
                    for right in ["C", "P"]:
                        from ib_insync import Option

                        opt_contract = Option(underlying, exp, strike, right, "SMART")
                        ticker = self._ib.reqMktData(opt_contract)
                        self._ib.sleep(0.1)

                        exp_date = date(int(exp[:4]), int(exp[4:6]), int(exp[6:8]))
                        dte = (exp_date - date.today()).days

                        rows.append({
                            "underlying": underlying,
                            "strike": float(strike),
                            "expiration": exp_date,
                            "option_type": "call" if right == "C" else "put",
                            "bid": float(ticker.bid) if ticker.bid else 0.0,
                            "ask": float(ticker.ask) if ticker.ask else 0.0,
                            "last": float(ticker.last) if ticker.last else 0.0,
                            "volume": int(ticker.volume) if ticker.volume else 0,
                            "open_interest": 0,
                            "dte": dte,
                        })

            return pd.DataFrame(rows)

        except DataSourceError:
            raise
        except Exception as e:
            raise DataSourceError(
                source="InteractiveBrokers",
                message=f"Fehler beim Abruf der Optionskette für {underlying}",
                original_error=e,
            )

    def get_stock_price(self, symbol: str) -> float:
        """Aktuellen Aktienkurs von Interactive Brokers abrufen.

        Args:
            symbol: Ticker-Symbol.

        Returns:
            Aktueller Kurs.

        Raises:
            DataSourceError: Bei Abruffehlern oder fehlender Verbindung.
        """
        if not self._connected or self._ib is None:
            raise DataSourceError(
                source="InteractiveBrokers",
                message="Keine aktive Verbindung. Bitte zuerst connect() aufrufen.",
            )

        try:
            from ib_insync import Stock

            contract = Stock(symbol, "SMART", "USD")
            self._ib.qualifyContracts(contract)
            ticker = self._ib.reqMktData(contract)
            self._ib.sleep(1)

            price = ticker.marketPrice()
            if price != price:  # NaN check
                raise DataSourceError(
                    source="InteractiveBrokers",
                    message=f"Kein gültiger Kurs für {symbol} verfügbar",
                )
            return float(price)

        except DataSourceError:
            raise
        except Exception as e:
            raise DataSourceError(
                source="InteractiveBrokers",
                message=f"Fehler beim Abruf des Kurses für {symbol}",
                original_error=e,
            )

    def get_earnings_calendar(self, symbol: str) -> list[date]:
        """Earnings-Termine von Interactive Brokers abrufen.

        Note: IB bietet keine direkte Earnings-API. Gibt leere Liste zurück.
        Für Earnings-Daten wird FinnhubAdapter empfohlen.

        Args:
            symbol: Ticker-Symbol.

        Returns:
            Leere Liste (IB unterstützt keine Earnings-Kalender direkt).
        """
        # IB bietet keine direkte Earnings-Kalender-API
        # Für Earnings-Daten sollte FinnhubAdapter verwendet werden
        return []


class FinnhubAdapter(DataSourceAdapter):
    """Finnhub API Adapter für Kurse, Fundamentaldaten und Earnings.

    Nutzt die Finnhub REST-API für Aktienkurse, Optionsketten-Daten
    und Earnings-Kalender.
    """

    def __init__(self, api_key: str):
        """FinnhubAdapter initialisieren.

        Args:
            api_key: Finnhub API-Schlüssel.
        """
        self.api_key = api_key
        self._base_url = "https://finnhub.io/api/v1"
        self._connected = False

    def connect(self) -> bool:
        """Verbindung zur Finnhub API prüfen.

        Validiert den API-Key durch einen Test-Request.

        Returns:
            True wenn der API-Key gültig ist.

        Raises:
            DataSourceError: Bei ungültigem API-Key oder Netzwerkfehler.
        """
        if not self.api_key:
            raise DataSourceError(
                source="Finnhub",
                message="Kein API-Key konfiguriert. Bitte FINNHUB_API_KEY setzen.",
            )

        try:
            import requests

            response = requests.get(
                f"{self._base_url}/stock/profile2",
                params={"symbol": "AAPL", "token": self.api_key},
                timeout=10,
            )

            if response.status_code == 401:
                raise DataSourceError(
                    source="Finnhub",
                    message="Ungültiger API-Key",
                )
            if response.status_code == 429:
                raise DataSourceError(
                    source="Finnhub",
                    message="API-Rate-Limit erreicht. Bitte später erneut versuchen.",
                )

            response.raise_for_status()
            self._connected = True
            return True

        except DataSourceError:
            raise
        except Exception as e:
            raise DataSourceError(
                source="Finnhub",
                message="Verbindung zur Finnhub API fehlgeschlagen",
                original_error=e,
            )

    def get_option_chain(self, underlying: str, expiration: Optional[date] = None) -> pd.DataFrame:
        """Optionskette von Finnhub abrufen.

        Note: Finnhub bietet eingeschränkte Optionsdaten. Für vollständige
        Optionsketten wird IBAdapter empfohlen.

        Args:
            underlying: Ticker-Symbol des Basiswerts.
            expiration: Optionales Verfallsdatum zur Filterung.

        Returns:
            DataFrame mit verfügbaren Optionsdaten.

        Raises:
            DataSourceError: Bei Abruffehlern.
        """
        if not self._connected:
            raise DataSourceError(
                source="Finnhub",
                message="Keine aktive Verbindung. Bitte zuerst connect() aufrufen.",
            )

        try:
            import requests

            # Finnhub bietet eingeschränkte Optionsdaten
            # Hier wird die verfügbare API genutzt
            response = requests.get(
                f"{self._base_url}/stock/option-chain",
                params={"symbol": underlying, "token": self.api_key},
                timeout=30,
            )

            if response.status_code != 200:
                raise DataSourceError(
                    source="Finnhub",
                    message=f"Optionskette für {underlying} nicht verfügbar (HTTP {response.status_code})",
                )

            data = response.json()
            rows = []

            for chain_entry in data.get("data", []):
                exp_str = chain_entry.get("expirationDate", "")
                if not exp_str:
                    continue

                exp_date = date.fromisoformat(exp_str)
                if expiration and exp_date != expiration:
                    continue

                dte = (exp_date - date.today()).days

                for option_type_key, option_type_name in [("options.C", "call"), ("options.P", "put")]:
                    # Finnhub nested structure
                    options_data = chain_entry.get(option_type_key, [])
                    for opt in options_data:
                        rows.append({
                            "underlying": underlying,
                            "strike": float(opt.get("strike", 0)),
                            "expiration": exp_date,
                            "option_type": option_type_name,
                            "bid": float(opt.get("bid", 0)),
                            "ask": float(opt.get("ask", 0)),
                            "last": float(opt.get("lastPrice", 0)),
                            "volume": int(opt.get("volume", 0)),
                            "open_interest": int(opt.get("openInterest", 0)),
                            "dte": dte,
                        })

            return pd.DataFrame(
                rows,
                columns=[
                    "underlying", "strike", "expiration", "option_type",
                    "bid", "ask", "last", "volume", "open_interest", "dte",
                ],
            )

        except DataSourceError:
            raise
        except Exception as e:
            raise DataSourceError(
                source="Finnhub",
                message=f"Fehler beim Abruf der Optionskette für {underlying}",
                original_error=e,
            )

    def get_stock_price(self, symbol: str) -> float:
        """Aktuellen Aktienkurs von Finnhub abrufen.

        Args:
            symbol: Ticker-Symbol.

        Returns:
            Aktueller Kurs (letzter Handelspreis).

        Raises:
            DataSourceError: Bei Abruffehlern.
        """
        if not self._connected:
            raise DataSourceError(
                source="Finnhub",
                message="Keine aktive Verbindung. Bitte zuerst connect() aufrufen.",
            )

        try:
            import requests

            response = requests.get(
                f"{self._base_url}/quote",
                params={"symbol": symbol, "token": self.api_key},
                timeout=10,
            )

            if response.status_code != 200:
                raise DataSourceError(
                    source="Finnhub",
                    message=f"Kurs für {symbol} nicht verfügbar (HTTP {response.status_code})",
                )

            data = response.json()
            price = data.get("c", 0.0)  # "c" = current price

            if not price or price <= 0:
                raise DataSourceError(
                    source="Finnhub",
                    message=f"Kein gültiger Kurs für {symbol} verfügbar",
                )

            return float(price)

        except DataSourceError:
            raise
        except Exception as e:
            raise DataSourceError(
                source="Finnhub",
                message=f"Fehler beim Abruf des Kurses für {symbol}",
                original_error=e,
            )

    def get_earnings_calendar(self, symbol: str) -> list[date]:
        """Earnings-Termine von Finnhub abrufen.

        Args:
            symbol: Ticker-Symbol.

        Returns:
            Liste zukünftiger Earnings-Termine.

        Raises:
            DataSourceError: Bei Abruffehlern.
        """
        if not self._connected:
            raise DataSourceError(
                source="Finnhub",
                message="Keine aktive Verbindung. Bitte zuerst connect() aufrufen.",
            )

        try:
            import requests

            today = date.today()
            response = requests.get(
                f"{self._base_url}/calendar/earnings",
                params={
                    "symbol": symbol,
                    "from": today.isoformat(),
                    "to": date(today.year + 1, today.month, today.day).isoformat()
                    if today.month <= 12
                    else today.isoformat(),
                    "token": self.api_key,
                },
                timeout=10,
            )

            if response.status_code != 200:
                raise DataSourceError(
                    source="Finnhub",
                    message=f"Earnings-Kalender für {symbol} nicht verfügbar (HTTP {response.status_code})",
                )

            data = response.json()
            earnings_dates = []

            for entry in data.get("earningsCalendar", []):
                if entry.get("symbol") == symbol:
                    earnings_date = date.fromisoformat(entry["date"])
                    if earnings_date >= today:
                        earnings_dates.append(earnings_date)

            return sorted(earnings_dates)

        except DataSourceError:
            raise
        except Exception as e:
            raise DataSourceError(
                source="Finnhub",
                message=f"Fehler beim Abruf des Earnings-Kalenders für {symbol}",
                original_error=e,
            )


class PolygonAdapter(DataSourceAdapter):
    """Polygon.io Adapter (optional).

    Stellt Verbindung zur Polygon.io REST-API her für Optionsketten,
    Aktienkurse und Earnings-Daten. Wird nur aktiviert wenn konfiguriert.
    """

    def __init__(self, api_key: str):
        """PolygonAdapter initialisieren.

        Args:
            api_key: Polygon.io API-Schlüssel.
        """
        self.api_key = api_key
        self._base_url = "https://api.polygon.io"
        self._connected = False

    def connect(self) -> bool:
        """Verbindung zur Polygon.io API prüfen.

        Validiert den API-Key durch einen Test-Request.

        Returns:
            True wenn der API-Key gültig ist.

        Raises:
            DataSourceError: Bei ungültigem API-Key oder Netzwerkfehler.
        """
        if not self.api_key:
            raise DataSourceError(
                source="Polygon",
                message="Kein API-Key konfiguriert. Bitte POLYGON_API_KEY setzen.",
            )

        try:
            import requests

            response = requests.get(
                f"{self._base_url}/v3/reference/tickers",
                params={"ticker": "AAPL", "apiKey": self.api_key},
                timeout=10,
            )

            if response.status_code == 401 or response.status_code == 403:
                raise DataSourceError(
                    source="Polygon",
                    message="Ungültiger API-Key oder fehlende Berechtigung",
                )
            if response.status_code == 429:
                raise DataSourceError(
                    source="Polygon",
                    message="API-Rate-Limit erreicht. Bitte später erneut versuchen.",
                )

            response.raise_for_status()
            self._connected = True
            return True

        except DataSourceError:
            raise
        except Exception as e:
            raise DataSourceError(
                source="Polygon",
                message="Verbindung zur Polygon.io API fehlgeschlagen",
                original_error=e,
            )

    def get_option_chain(self, underlying: str, expiration: Optional[date] = None) -> pd.DataFrame:
        """Optionskette von Polygon.io abrufen.

        Args:
            underlying: Ticker-Symbol des Basiswerts.
            expiration: Optionales Verfallsdatum zur Filterung.

        Returns:
            DataFrame mit Optionskette.

        Raises:
            DataSourceError: Bei Abruffehlern.
        """
        if not self._connected:
            raise DataSourceError(
                source="Polygon",
                message="Keine aktive Verbindung. Bitte zuerst connect() aufrufen.",
            )

        try:
            import requests

            params = {
                "underlying_ticker": underlying,
                "apiKey": self.api_key,
                "limit": 250,
            }
            if expiration:
                params["expiration_date"] = expiration.isoformat()

            response = requests.get(
                f"{self._base_url}/v3/snapshot/options/{underlying}",
                params=params,
                timeout=30,
            )

            if response.status_code != 200:
                raise DataSourceError(
                    source="Polygon",
                    message=f"Optionskette für {underlying} nicht verfügbar (HTTP {response.status_code})",
                )

            data = response.json()
            rows = []

            for result in data.get("results", []):
                details = result.get("details", {})
                day = result.get("day", {})

                exp_str = details.get("expiration_date", "")
                if not exp_str:
                    continue

                exp_date = date.fromisoformat(exp_str)
                dte = (exp_date - date.today()).days

                contract_type = details.get("contract_type", "").lower()
                if contract_type not in ("call", "put"):
                    continue

                rows.append({
                    "underlying": underlying,
                    "strike": float(details.get("strike_price", 0)),
                    "expiration": exp_date,
                    "option_type": contract_type,
                    "bid": float(result.get("last_quote", {}).get("bid", 0)),
                    "ask": float(result.get("last_quote", {}).get("ask", 0)),
                    "last": float(day.get("close", 0)),
                    "volume": int(day.get("volume", 0)),
                    "open_interest": int(result.get("open_interest", 0)),
                    "dte": dte,
                })

            return pd.DataFrame(
                rows,
                columns=[
                    "underlying", "strike", "expiration", "option_type",
                    "bid", "ask", "last", "volume", "open_interest", "dte",
                ],
            )

        except DataSourceError:
            raise
        except Exception as e:
            raise DataSourceError(
                source="Polygon",
                message=f"Fehler beim Abruf der Optionskette für {underlying}",
                original_error=e,
            )

    def get_stock_price(self, symbol: str) -> float:
        """Aktuellen Aktienkurs von Polygon.io abrufen.

        Args:
            symbol: Ticker-Symbol.

        Returns:
            Aktueller Kurs (letzter Schlusskurs).

        Raises:
            DataSourceError: Bei Abruffehlern.
        """
        if not self._connected:
            raise DataSourceError(
                source="Polygon",
                message="Keine aktive Verbindung. Bitte zuerst connect() aufrufen.",
            )

        try:
            import requests

            response = requests.get(
                f"{self._base_url}/v2/aggs/ticker/{symbol}/prev",
                params={"apiKey": self.api_key},
                timeout=10,
            )

            if response.status_code != 200:
                raise DataSourceError(
                    source="Polygon",
                    message=f"Kurs für {symbol} nicht verfügbar (HTTP {response.status_code})",
                )

            data = response.json()
            results = data.get("results", [])

            if not results:
                raise DataSourceError(
                    source="Polygon",
                    message=f"Kein gültiger Kurs für {symbol} verfügbar",
                )

            price = results[0].get("c", 0.0)  # "c" = close price
            if not price or price <= 0:
                raise DataSourceError(
                    source="Polygon",
                    message=f"Kein gültiger Kurs für {symbol} verfügbar",
                )

            return float(price)

        except DataSourceError:
            raise
        except Exception as e:
            raise DataSourceError(
                source="Polygon",
                message=f"Fehler beim Abruf des Kurses für {symbol}",
                original_error=e,
            )

    def get_earnings_calendar(self, symbol: str) -> list[date]:
        """Earnings-Termine von Polygon.io abrufen.

        Note: Polygon.io bietet eingeschränkte Earnings-Daten im Basis-Plan.
        Für umfassende Earnings-Daten wird FinnhubAdapter empfohlen.

        Args:
            symbol: Ticker-Symbol.

        Returns:
            Liste zukünftiger Earnings-Termine (kann leer sein).

        Raises:
            DataSourceError: Bei Abruffehlern.
        """
        if not self._connected:
            raise DataSourceError(
                source="Polygon",
                message="Keine aktive Verbindung. Bitte zuerst connect() aufrufen.",
            )

        try:
            import requests

            # Polygon bietet Earnings über den Financials-Endpoint
            # Für zukünftige Termine ist die Abdeckung eingeschränkt
            response = requests.get(
                f"{self._base_url}/vX/reference/financials",
                params={
                    "ticker": symbol,
                    "apiKey": self.api_key,
                    "limit": 4,
                },
                timeout=10,
            )

            if response.status_code != 200:
                # Nicht-kritischer Fehler - leere Liste zurückgeben
                return []

            # Polygon bietet keine direkte Earnings-Kalender-API
            # Zukünftige Termine müssen aus anderen Quellen bezogen werden
            return []

        except DataSourceError:
            raise
        except Exception as e:
            raise DataSourceError(
                source="Polygon",
                message=f"Fehler beim Abruf des Earnings-Kalenders für {symbol}",
                original_error=e,
            )


class MarketDataLoader:
    """Hauptklasse für den Marktdaten-Abruf mit Adapter-Orchestrierung.

    Orchestriert mehrere DataSourceAdapter und stellt eine einheitliche
    Schnittstelle für den Abruf von Marktdaten bereit. Implementiert
    Retry-Logik mit exponentiellem Backoff und normalisiert alle Daten
    in ein einheitliches Schema.
    """

    # Einheitliches Schema für Option Chain DataFrames
    OPTION_CHAIN_COLUMNS = [
        "underlying", "strike", "expiration", "option_type",
        "bid", "ask", "last", "volume", "open_interest", "dte",
    ]

    def __init__(self, adapters: list[DataSourceAdapter], config: Optional[dict] = None):
        """MarketDataLoader initialisieren.

        Args:
            adapters: Liste von DataSourceAdapter-Instanzen, sortiert nach Priorität.
                      Der erste erfolgreiche Adapter wird verwendet.
            config: Optionale Konfiguration mit Parametern wie:
                    - max_retries: Maximale Anzahl Wiederholungsversuche (Standard: 3)
                    - base_delay: Basis-Verzögerung in Sekunden für Backoff (Standard: 1.0)
        """
        if not adapters:
            raise ValueError("Mindestens ein Adapter muss konfiguriert sein.")
        self.adapters = adapters
        self.config = config or {}
        self._max_retries = self.config.get("max_retries", 3)
        self._base_delay = self.config.get("base_delay", 1.0)

    def _execute_with_retry(self, operation_name: str, func, *args, **kwargs):
        """Operation mit Retry und exponentiellem Backoff ausführen.

        Versucht die Operation auf allen Adaptern in Reihenfolge.
        Bei Fehlern wird mit exponentiellem Backoff wiederholt.

        Args:
            operation_name: Name der Operation für Logging.
            func: Callable, das den Adapter als erstes Argument erhält.
            *args: Zusätzliche Argumente für func.
            **kwargs: Zusätzliche Keyword-Argumente für func.

        Returns:
            Ergebnis der erfolgreichen Operation.

        Raises:
            DataSourceError: Wenn alle Adapter und Retries fehlschlagen.
        """
        errors: list[str] = []

        for adapter in self.adapters:
            adapter_name = type(adapter).__name__
            last_error: Optional[Exception] = None

            for attempt in range(1, self._max_retries + 1):
                try:
                    logger.debug(
                        f"{operation_name}: Versuch {attempt}/{self._max_retries} "
                        f"mit {adapter_name}"
                    )
                    result = func(adapter, *args, **kwargs)
                    logger.info(
                        f"{operation_name}: Erfolgreich mit {adapter_name} "
                        f"(Versuch {attempt})"
                    )
                    return result
                except DataSourceError as e:
                    last_error = e
                    delay = self._base_delay * (2 ** (attempt - 1))
                    logger.warning(
                        f"{operation_name}: Fehler mit {adapter_name} "
                        f"(Versuch {attempt}/{self._max_retries}): {e}"
                    )
                    if attempt < self._max_retries:
                        logger.debug(f"Warte {delay:.1f}s vor nächstem Versuch...")
                        time.sleep(delay)
                except Exception as e:
                    last_error = e
                    delay = self._base_delay * (2 ** (attempt - 1))
                    logger.warning(
                        f"{operation_name}: Unerwarteter Fehler mit {adapter_name} "
                        f"(Versuch {attempt}/{self._max_retries}): {e}"
                    )
                    if attempt < self._max_retries:
                        logger.debug(f"Warte {delay:.1f}s vor nächstem Versuch...")
                        time.sleep(delay)

            error_msg = f"{adapter_name}: {last_error}"
            errors.append(error_msg)
            logger.error(
                f"{operation_name}: Alle {self._max_retries} Versuche mit "
                f"{adapter_name} fehlgeschlagen."
            )

        # Alle Adapter fehlgeschlagen
        aggregated_msg = (
            f"{operation_name} fehlgeschlagen. Alle Adapter erschöpft. "
            f"Fehler: {'; '.join(errors)}"
        )
        logger.error(aggregated_msg)
        raise DataSourceError(
            source="MarketDataLoader",
            message=aggregated_msg,
        )

    def _normalize_option_chain(self, df: pd.DataFrame, underlying: str) -> pd.DataFrame:
        """Option Chain DataFrame in einheitliches Schema normalisieren.

        Stellt sicher, dass alle Pflichtfelder vorhanden sind und die
        korrekten Datentypen aufweisen.

        Args:
            df: Roh-DataFrame vom Adapter.
            underlying: Ticker-Symbol des Basiswerts.

        Returns:
            Normalisiertes DataFrame mit einheitlichem Schema.
        """
        if df.empty:
            return pd.DataFrame(columns=self.OPTION_CHAIN_COLUMNS)

        # Sicherstellen, dass alle Spalten vorhanden sind
        normalized = pd.DataFrame()
        normalized["underlying"] = df["underlying"] if "underlying" in df.columns else underlying
        normalized["strike"] = pd.to_numeric(df.get("strike", 0), errors="coerce").fillna(0.0)
        normalized["expiration"] = pd.to_datetime(
            df.get("expiration", pd.NaT), errors="coerce"
        ).dt.date
        normalized["option_type"] = (
            df.get("option_type", "").astype(str).str.lower()
        )
        normalized["bid"] = pd.to_numeric(df.get("bid", 0), errors="coerce").fillna(0.0)
        normalized["ask"] = pd.to_numeric(df.get("ask", 0), errors="coerce").fillna(0.0)
        normalized["last"] = pd.to_numeric(df.get("last", 0), errors="coerce").fillna(0.0)
        normalized["volume"] = (
            pd.to_numeric(df.get("volume", 0), errors="coerce").fillna(0).astype(int)
        )
        normalized["open_interest"] = (
            pd.to_numeric(df.get("open_interest", 0), errors="coerce").fillna(0).astype(int)
        )
        normalized["dte"] = (
            pd.to_numeric(df.get("dte", 0), errors="coerce").fillna(0).astype(int)
        )

        return normalized[self.OPTION_CHAIN_COLUMNS]

    def load_option_chain(self, underlying: str) -> pd.DataFrame:
        """Optionskette laden und in einheitliches DataFrame-Format normalisieren.

        Versucht Adapter in Reihenfolge mit Retry-Logik. Das Ergebnis wird
        in das einheitliche Schema normalisiert.

        Args:
            underlying: Ticker-Symbol des Basiswerts (z.B. "AAPL").

        Returns:
            DataFrame mit Spalten: underlying, strike, expiration, option_type,
            bid, ask, last, volume, open_interest, dte

        Raises:
            DataSourceError: Wenn alle Adapter fehlschlagen.
        """
        logger.info(f"Lade Optionskette für {underlying}...")

        def _fetch_chain(adapter: DataSourceAdapter, symbol: str) -> pd.DataFrame:
            return adapter.get_option_chain(symbol)

        raw_df = self._execute_with_retry(
            f"load_option_chain({underlying})",
            _fetch_chain,
            underlying,
        )

        normalized = self._normalize_option_chain(raw_df, underlying)
        logger.info(
            f"Optionskette für {underlying} geladen: {len(normalized)} Kontrakte"
        )
        return normalized

    def load_stock_data(self, symbols: list[str]) -> pd.DataFrame:
        """Aktienkurse für mehrere Symbole laden.

        Versucht für jedes Symbol den Kurs über die konfigurierten Adapter
        abzurufen. Fehlgeschlagene Symbole werden mit NaN markiert und
        eine Warnung protokolliert.

        Args:
            symbols: Liste von Ticker-Symbolen (z.B. ["AAPL", "MSFT", "SPY"]).

        Returns:
            DataFrame mit Spalten: symbol, price, timestamp
        """
        logger.info(f"Lade Aktienkurse für {len(symbols)} Symbole...")
        rows: list[dict] = []

        for symbol in symbols:
            try:
                def _fetch_price(adapter: DataSourceAdapter, sym: str) -> float:
                    return adapter.get_stock_price(sym)

                price = self._execute_with_retry(
                    f"load_stock_data({symbol})",
                    _fetch_price,
                    symbol,
                )
                rows.append({
                    "symbol": symbol,
                    "price": float(price),
                    "timestamp": pd.Timestamp.now(),
                })
            except DataSourceError as e:
                logger.warning(f"Kurs für {symbol} nicht verfügbar: {e}")
                rows.append({
                    "symbol": symbol,
                    "price": float("nan"),
                    "timestamp": pd.Timestamp.now(),
                })

        df = pd.DataFrame(rows, columns=["symbol", "price", "timestamp"])
        loaded_count = df["price"].notna().sum()
        logger.info(f"Aktienkurse geladen: {loaded_count}/{len(symbols)} erfolgreich")
        return df

    def load_historical_prices(self, symbol: str, days: int = 252) -> pd.DataFrame:
        """Historische Kursdaten laden.

        Versucht historische Preisdaten über die konfigurierten Adapter
        abzurufen. Nutzt get_stock_price als Fallback für den aktuellen Kurs,
        wenn keine historischen Daten verfügbar sind.

        Args:
            symbol: Ticker-Symbol (z.B. "AAPL").
            days: Anzahl der historischen Handelstage (Standard: 252 = 1 Jahr).

        Returns:
            DataFrame mit Spalten: date, symbol, close

        Raises:
            DataSourceError: Wenn keine Daten abgerufen werden können.
        """
        logger.info(f"Lade historische Kursdaten für {symbol} ({days} Tage)...")

        def _fetch_historical(adapter: DataSourceAdapter, sym: str) -> pd.DataFrame:
            # Versuche zuerst, ob der Adapter eine get_historical_prices Methode hat
            if hasattr(adapter, "get_historical_prices"):
                return adapter.get_historical_prices(sym, days)

            # Fallback: Aktuellen Kurs abrufen und als einzelnen Datenpunkt zurückgeben
            price = adapter.get_stock_price(sym)
            return pd.DataFrame([{
                "date": date.today(),
                "symbol": sym,
                "close": float(price),
            }])

        raw_df = self._execute_with_retry(
            f"load_historical_prices({symbol}, {days})",
            _fetch_historical,
            symbol,
        )

        # Normalisierung: Sicherstellen, dass die erwarteten Spalten vorhanden sind
        normalized = pd.DataFrame()
        normalized["date"] = pd.to_datetime(
            raw_df.get("date", pd.NaT), errors="coerce"
        ).dt.date
        normalized["symbol"] = raw_df.get("symbol", symbol)
        normalized["close"] = pd.to_numeric(
            raw_df.get("close", 0), errors="coerce"
        ).fillna(0.0)

        logger.info(
            f"Historische Kursdaten für {symbol} geladen: {len(normalized)} Datenpunkte"
        )
        return normalized
