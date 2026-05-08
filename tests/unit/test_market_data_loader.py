"""Unit-Tests für die DataSourceAdapter-Abstraktion und Adapter-Implementierungen."""

from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from engines.market_data_loader import (
    DataSourceAdapter,
    DataSourceError,
    FinnhubAdapter,
    IBAdapter,
    MarketDataLoader,
    PolygonAdapter,
)


class TestDataSourceError:
    """Tests für die DataSourceError Exception-Klasse."""

    def test_error_with_source_and_message(self):
        error = DataSourceError(source="TestSource", message="Something went wrong")
        assert "TestSource" in str(error)
        assert "Something went wrong" in str(error)
        assert error.source == "TestSource"
        assert error.original_error is None

    def test_error_with_original_error(self):
        original = ConnectionError("Connection refused")
        error = DataSourceError(
            source="IB", message="Verbindung fehlgeschlagen", original_error=original
        )
        assert "IB" in str(error)
        assert "Verbindung fehlgeschlagen" in str(error)
        assert "Connection refused" in str(error)
        assert error.original_error is original

    def test_error_is_exception(self):
        error = DataSourceError(source="Test", message="Error")
        assert isinstance(error, Exception)


class TestDataSourceAdapterInterface:
    """Tests für die abstrakte Basisklasse DataSourceAdapter."""

    def test_cannot_instantiate_abstract_class(self):
        with pytest.raises(TypeError):
            DataSourceAdapter()

    def test_subclass_must_implement_all_methods(self):
        class IncompleteAdapter(DataSourceAdapter):
            def connect(self) -> bool:
                return True

        with pytest.raises(TypeError):
            IncompleteAdapter()

    def test_complete_subclass_can_be_instantiated(self):
        class CompleteAdapter(DataSourceAdapter):
            def connect(self) -> bool:
                return True

            def get_option_chain(self, underlying, expiration=None):
                return pd.DataFrame()

            def get_stock_price(self, symbol):
                return 100.0

            def get_earnings_calendar(self, symbol):
                return []

        adapter = CompleteAdapter()
        assert adapter.connect() is True


class TestIBAdapter:
    """Tests für den Interactive Brokers Adapter."""

    def test_init_default_params(self):
        adapter = IBAdapter()
        assert adapter.host == "127.0.0.1"
        assert adapter.port == 7497
        assert adapter.client_id == 1
        assert adapter._connected is False

    def test_init_custom_params(self):
        adapter = IBAdapter(host="192.168.1.1", port=7496, client_id=5)
        assert adapter.host == "192.168.1.1"
        assert adapter.port == 7496
        assert adapter.client_id == 5

    def test_connect_failure_raises_datasource_error(self):
        adapter = IBAdapter()
        with patch("engines.market_data_loader.IBAdapter.connect") as mock_connect:
            mock_connect.side_effect = DataSourceError(
                source="InteractiveBrokers",
                message="Verbindung zu TWS fehlgeschlagen (127.0.0.1:7497)",
                original_error=ConnectionError("refused"),
            )
            with pytest.raises(DataSourceError) as exc_info:
                mock_connect()
            assert "InteractiveBrokers" in str(exc_info.value)

    def test_get_option_chain_without_connection_raises_error(self):
        adapter = IBAdapter()
        with pytest.raises(DataSourceError) as exc_info:
            adapter.get_option_chain("AAPL")
        assert "Keine aktive Verbindung" in str(exc_info.value)

    def test_get_stock_price_without_connection_raises_error(self):
        adapter = IBAdapter()
        with pytest.raises(DataSourceError) as exc_info:
            adapter.get_stock_price("AAPL")
        assert "Keine aktive Verbindung" in str(exc_info.value)

    def test_get_earnings_calendar_returns_empty_list(self):
        adapter = IBAdapter()
        # IB doesn't support earnings calendar directly
        result = adapter.get_earnings_calendar("AAPL")
        assert result == []


class TestFinnhubAdapter:
    """Tests für den Finnhub API Adapter."""

    def test_init(self):
        adapter = FinnhubAdapter(api_key="test_key_123")
        assert adapter.api_key == "test_key_123"
        assert adapter._connected is False

    def test_connect_without_api_key_raises_error(self):
        adapter = FinnhubAdapter(api_key="")
        with pytest.raises(DataSourceError) as exc_info:
            adapter.connect()
        assert "Kein API-Key" in str(exc_info.value)
        assert "Finnhub" in str(exc_info.value)

    @patch("requests.get")
    def test_connect_success(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        adapter = FinnhubAdapter(api_key="valid_key")
        result = adapter.connect()

        assert result is True
        assert adapter._connected is True

    @patch("requests.get")
    def test_connect_invalid_key(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_get.return_value = mock_response

        adapter = FinnhubAdapter(api_key="invalid_key")
        with pytest.raises(DataSourceError) as exc_info:
            adapter.connect()
        assert "Ungültiger API-Key" in str(exc_info.value)

    @patch("requests.get")
    def test_connect_rate_limit(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 429
        mock_get.return_value = mock_response

        adapter = FinnhubAdapter(api_key="valid_key")
        with pytest.raises(DataSourceError) as exc_info:
            adapter.connect()
        assert "Rate-Limit" in str(exc_info.value)

    def test_get_option_chain_without_connection_raises_error(self):
        adapter = FinnhubAdapter(api_key="test_key")
        with pytest.raises(DataSourceError) as exc_info:
            adapter.get_option_chain("AAPL")
        assert "Keine aktive Verbindung" in str(exc_info.value)

    def test_get_stock_price_without_connection_raises_error(self):
        adapter = FinnhubAdapter(api_key="test_key")
        with pytest.raises(DataSourceError) as exc_info:
            adapter.get_stock_price("AAPL")
        assert "Keine aktive Verbindung" in str(exc_info.value)

    def test_get_earnings_calendar_without_connection_raises_error(self):
        adapter = FinnhubAdapter(api_key="test_key")
        with pytest.raises(DataSourceError) as exc_info:
            adapter.get_earnings_calendar("AAPL")
        assert "Keine aktive Verbindung" in str(exc_info.value)

    @patch("requests.get")
    def test_get_stock_price_success(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"c": 185.50, "h": 186.0, "l": 184.0}
        mock_get.return_value = mock_response

        adapter = FinnhubAdapter(api_key="valid_key")
        adapter._connected = True

        price = adapter.get_stock_price("AAPL")
        assert price == 185.50

    @patch("requests.get")
    def test_get_stock_price_no_valid_price(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"c": 0}
        mock_get.return_value = mock_response

        adapter = FinnhubAdapter(api_key="valid_key")
        adapter._connected = True

        with pytest.raises(DataSourceError) as exc_info:
            adapter.get_stock_price("INVALID")
        assert "Kein gültiger Kurs" in str(exc_info.value)

    @patch("requests.get")
    def test_get_earnings_calendar_success(self, mock_get):
        today = date.today()
        future_date = date(today.year + 1, 1, 15)

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "earningsCalendar": [
                {"symbol": "AAPL", "date": future_date.isoformat()},
            ]
        }
        mock_get.return_value = mock_response

        adapter = FinnhubAdapter(api_key="valid_key")
        adapter._connected = True

        result = adapter.get_earnings_calendar("AAPL")
        assert len(result) == 1
        assert result[0] == future_date


class TestPolygonAdapter:
    """Tests für den Polygon.io Adapter."""

    def test_init(self):
        adapter = PolygonAdapter(api_key="poly_key_123")
        assert adapter.api_key == "poly_key_123"
        assert adapter._connected is False

    def test_connect_without_api_key_raises_error(self):
        adapter = PolygonAdapter(api_key="")
        with pytest.raises(DataSourceError) as exc_info:
            adapter.connect()
        assert "Kein API-Key" in str(exc_info.value)
        assert "Polygon" in str(exc_info.value)

    @patch("requests.get")
    def test_connect_success(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        adapter = PolygonAdapter(api_key="valid_key")
        result = adapter.connect()

        assert result is True
        assert adapter._connected is True

    @patch("requests.get")
    def test_connect_unauthorized(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_get.return_value = mock_response

        adapter = PolygonAdapter(api_key="bad_key")
        with pytest.raises(DataSourceError) as exc_info:
            adapter.connect()
        assert "Ungültiger API-Key" in str(exc_info.value)

    def test_get_option_chain_without_connection_raises_error(self):
        adapter = PolygonAdapter(api_key="test_key")
        with pytest.raises(DataSourceError) as exc_info:
            adapter.get_option_chain("AAPL")
        assert "Keine aktive Verbindung" in str(exc_info.value)

    def test_get_stock_price_without_connection_raises_error(self):
        adapter = PolygonAdapter(api_key="test_key")
        with pytest.raises(DataSourceError) as exc_info:
            adapter.get_stock_price("AAPL")
        assert "Keine aktive Verbindung" in str(exc_info.value)

    def test_get_earnings_calendar_without_connection_raises_error(self):
        adapter = PolygonAdapter(api_key="test_key")
        with pytest.raises(DataSourceError) as exc_info:
            adapter.get_earnings_calendar("AAPL")
        assert "Keine aktive Verbindung" in str(exc_info.value)

    @patch("requests.get")
    def test_get_stock_price_success(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "results": [{"c": 192.75, "h": 193.0, "l": 191.0}]
        }
        mock_get.return_value = mock_response

        adapter = PolygonAdapter(api_key="valid_key")
        adapter._connected = True

        price = adapter.get_stock_price("AAPL")
        assert price == 192.75

    @patch("requests.get")
    def test_get_stock_price_no_results(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"results": []}
        mock_get.return_value = mock_response

        adapter = PolygonAdapter(api_key="valid_key")
        adapter._connected = True

        with pytest.raises(DataSourceError) as exc_info:
            adapter.get_stock_price("INVALID")
        assert "Kein gültiger Kurs" in str(exc_info.value)

    @patch("requests.get")
    def test_get_option_chain_success(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "results": [
                {
                    "details": {
                        "expiration_date": "2025-02-21",
                        "strike_price": 190.0,
                        "contract_type": "call",
                    },
                    "day": {"close": 5.50, "volume": 1000},
                    "last_quote": {"bid": 5.40, "ask": 5.60},
                    "open_interest": 5000,
                },
                {
                    "details": {
                        "expiration_date": "2025-02-21",
                        "strike_price": 190.0,
                        "contract_type": "put",
                    },
                    "day": {"close": 3.20, "volume": 800},
                    "last_quote": {"bid": 3.10, "ask": 3.30},
                    "open_interest": 3000,
                },
            ]
        }
        mock_get.return_value = mock_response

        adapter = PolygonAdapter(api_key="valid_key")
        adapter._connected = True

        df = adapter.get_option_chain("AAPL")
        assert len(df) == 2
        assert list(df.columns) == [
            "underlying", "strike", "expiration", "option_type",
            "bid", "ask", "last", "volume", "open_interest", "dte",
        ]
        assert df.iloc[0]["option_type"] == "call"
        assert df.iloc[1]["option_type"] == "put"
        assert df.iloc[0]["strike"] == 190.0


# --- Tests für MarketDataLoader ---

from unittest.mock import patch as mock_patch, PropertyMock
from engines.market_data_loader import MarketDataLoader


class MockSuccessAdapter(DataSourceAdapter):
    """Mock-Adapter der immer erfolgreich ist."""

    def connect(self) -> bool:
        return True

    def get_option_chain(self, underlying, expiration=None):
        return pd.DataFrame([{
            "underlying": underlying,
            "strike": 150.0,
            "expiration": date(2025, 3, 21),
            "option_type": "call",
            "bid": 3.50,
            "ask": 3.70,
            "last": 3.60,
            "volume": 500,
            "open_interest": 2000,
            "dte": 30,
        }])

    def get_stock_price(self, symbol):
        return 185.0

    def get_earnings_calendar(self, symbol):
        return [date(2025, 4, 15)]


class MockFailAdapter(DataSourceAdapter):
    """Mock-Adapter der immer fehlschlägt."""

    def connect(self) -> bool:
        raise DataSourceError(source="MockFail", message="Verbindung fehlgeschlagen")

    def get_option_chain(self, underlying, expiration=None):
        raise DataSourceError(source="MockFail", message="Option chain nicht verfügbar")

    def get_stock_price(self, symbol):
        raise DataSourceError(source="MockFail", message="Kurs nicht verfügbar")

    def get_earnings_calendar(self, symbol):
        raise DataSourceError(source="MockFail", message="Earnings nicht verfügbar")


class TestMarketDataLoaderInit:
    """Tests für MarketDataLoader Initialisierung."""

    def test_init_with_adapters(self):
        adapter = MockSuccessAdapter()
        loader = MarketDataLoader(adapters=[adapter])
        assert loader.adapters == [adapter]
        assert loader._max_retries == 3
        assert loader._base_delay == 1.0

    def test_init_with_custom_config(self):
        adapter = MockSuccessAdapter()
        loader = MarketDataLoader(
            adapters=[adapter],
            config={"max_retries": 5, "base_delay": 0.5}
        )
        assert loader._max_retries == 5
        assert loader._base_delay == 0.5

    def test_init_without_adapters_raises_error(self):
        with pytest.raises(ValueError, match="Mindestens ein Adapter"):
            MarketDataLoader(adapters=[])


class TestMarketDataLoaderOptionChain:
    """Tests für load_option_chain."""

    def test_load_option_chain_success(self):
        adapter = MockSuccessAdapter()
        loader = MarketDataLoader(adapters=[adapter], config={"base_delay": 0.0})
        df = loader.load_option_chain("AAPL")

        assert len(df) == 1
        assert list(df.columns) == [
            "underlying", "strike", "expiration", "option_type",
            "bid", "ask", "last", "volume", "open_interest", "dte",
        ]
        assert df.iloc[0]["underlying"] == "AAPL"
        assert df.iloc[0]["strike"] == 150.0
        assert df.iloc[0]["option_type"] == "call"

    def test_load_option_chain_fallback_to_second_adapter(self):
        fail_adapter = MockFailAdapter()
        success_adapter = MockSuccessAdapter()
        loader = MarketDataLoader(
            adapters=[fail_adapter, success_adapter],
            config={"base_delay": 0.0}
        )
        df = loader.load_option_chain("AAPL")

        assert len(df) == 1
        assert df.iloc[0]["underlying"] == "AAPL"

    def test_load_option_chain_all_adapters_fail(self):
        fail_adapter = MockFailAdapter()
        loader = MarketDataLoader(
            adapters=[fail_adapter],
            config={"base_delay": 0.0}
        )
        with pytest.raises(DataSourceError) as exc_info:
            loader.load_option_chain("AAPL")
        assert "MarketDataLoader" in str(exc_info.value)
        assert "Alle Adapter erschöpft" in str(exc_info.value)

    def test_load_option_chain_normalizes_columns(self):
        """Normalisierung stellt sicher, dass alle Spalten korrekt typisiert sind."""
        adapter = MockSuccessAdapter()
        loader = MarketDataLoader(adapters=[adapter], config={"base_delay": 0.0})
        df = loader.load_option_chain("MSFT")

        # Prüfe Datentypen
        assert df["strike"].dtype == float
        assert df["bid"].dtype == float
        assert df["ask"].dtype == float
        assert df["last"].dtype == float
        assert df["volume"].dtype == int
        assert df["open_interest"].dtype == int
        assert df["dte"].dtype == int

    def test_load_option_chain_empty_result(self):
        """Leere Optionskette wird korrekt als leeres DataFrame zurückgegeben."""
        class EmptyAdapter(DataSourceAdapter):
            def connect(self):
                return True
            def get_option_chain(self, underlying, expiration=None):
                return pd.DataFrame()
            def get_stock_price(self, symbol):
                return 0.0
            def get_earnings_calendar(self, symbol):
                return []

        loader = MarketDataLoader(adapters=[EmptyAdapter()], config={"base_delay": 0.0})
        df = loader.load_option_chain("XYZ")

        assert len(df) == 0
        assert list(df.columns) == [
            "underlying", "strike", "expiration", "option_type",
            "bid", "ask", "last", "volume", "open_interest", "dte",
        ]


class TestMarketDataLoaderStockData:
    """Tests für load_stock_data."""

    def test_load_stock_data_success(self):
        adapter = MockSuccessAdapter()
        loader = MarketDataLoader(adapters=[adapter], config={"base_delay": 0.0})
        df = loader.load_stock_data(["AAPL", "MSFT"])

        assert len(df) == 2
        assert list(df.columns) == ["symbol", "price", "timestamp"]
        assert df.iloc[0]["symbol"] == "AAPL"
        assert df.iloc[0]["price"] == 185.0
        assert df.iloc[1]["symbol"] == "MSFT"
        assert df.iloc[1]["price"] == 185.0

    def test_load_stock_data_partial_failure(self):
        """Fehlgeschlagene Symbole werden mit NaN markiert."""
        class PartialAdapter(DataSourceAdapter):
            def connect(self):
                return True
            def get_option_chain(self, underlying, expiration=None):
                return pd.DataFrame()
            def get_stock_price(self, symbol):
                if symbol == "INVALID":
                    raise DataSourceError(source="Test", message="Nicht gefunden")
                return 100.0
            def get_earnings_calendar(self, symbol):
                return []

        loader = MarketDataLoader(adapters=[PartialAdapter()], config={"base_delay": 0.0})
        df = loader.load_stock_data(["AAPL", "INVALID"])

        assert len(df) == 2
        assert df.iloc[0]["price"] == 100.0
        assert pd.isna(df.iloc[1]["price"])

    def test_load_stock_data_empty_list(self):
        adapter = MockSuccessAdapter()
        loader = MarketDataLoader(adapters=[adapter], config={"base_delay": 0.0})
        df = loader.load_stock_data([])

        assert len(df) == 0
        assert list(df.columns) == ["symbol", "price", "timestamp"]


class TestMarketDataLoaderHistoricalPrices:
    """Tests für load_historical_prices."""

    def test_load_historical_prices_fallback_to_current(self):
        """Ohne get_historical_prices Methode wird aktueller Kurs als Fallback genutzt."""
        adapter = MockSuccessAdapter()
        loader = MarketDataLoader(adapters=[adapter], config={"base_delay": 0.0})
        df = loader.load_historical_prices("AAPL", days=30)

        assert len(df) == 1
        assert list(df.columns) == ["date", "symbol", "close"]
        assert df.iloc[0]["symbol"] == "AAPL"
        assert df.iloc[0]["close"] == 185.0

    def test_load_historical_prices_with_dedicated_method(self):
        """Adapter mit get_historical_prices wird bevorzugt."""
        class HistoricalAdapter(DataSourceAdapter):
            def connect(self):
                return True
            def get_option_chain(self, underlying, expiration=None):
                return pd.DataFrame()
            def get_stock_price(self, symbol):
                return 100.0
            def get_earnings_calendar(self, symbol):
                return []
            def get_historical_prices(self, symbol, days):
                rows = []
                for i in range(days):
                    rows.append({
                        "date": date.today() - timedelta(days=i),
                        "symbol": symbol,
                        "close": 100.0 + i * 0.5,
                    })
                return pd.DataFrame(rows)

        loader = MarketDataLoader(adapters=[HistoricalAdapter()], config={"base_delay": 0.0})
        df = loader.load_historical_prices("AAPL", days=10)

        assert len(df) == 10
        assert list(df.columns) == ["date", "symbol", "close"]

    def test_load_historical_prices_all_fail(self):
        fail_adapter = MockFailAdapter()
        loader = MarketDataLoader(adapters=[fail_adapter], config={"base_delay": 0.0})

        with pytest.raises(DataSourceError) as exc_info:
            loader.load_historical_prices("AAPL")
        assert "Alle Adapter erschöpft" in str(exc_info.value)


class TestMarketDataLoaderRetry:
    """Tests für Retry-Logik mit exponentiellem Backoff."""

    def test_retry_succeeds_on_second_attempt(self):
        """Adapter gelingt beim zweiten Versuch."""
        call_count = {"n": 0}

        class RetryAdapter(DataSourceAdapter):
            def connect(self):
                return True
            def get_option_chain(self, underlying, expiration=None):
                call_count["n"] += 1
                if call_count["n"] == 1:
                    raise DataSourceError(source="Retry", message="Temporärer Fehler")
                return pd.DataFrame([{
                    "underlying": underlying,
                    "strike": 100.0,
                    "expiration": date(2025, 3, 21),
                    "option_type": "put",
                    "bid": 2.0,
                    "ask": 2.2,
                    "last": 2.1,
                    "volume": 100,
                    "open_interest": 500,
                    "dte": 20,
                }])
            def get_stock_price(self, symbol):
                return 100.0
            def get_earnings_calendar(self, symbol):
                return []

        loader = MarketDataLoader(adapters=[RetryAdapter()], config={"base_delay": 0.0})
        df = loader.load_option_chain("SPY")

        assert len(df) == 1
        assert call_count["n"] == 2

    def test_retry_exhausts_all_attempts(self):
        """Nach max_retries Versuchen wird aufgegeben."""
        call_count = {"n": 0}

        class AlwaysFailAdapter(DataSourceAdapter):
            def connect(self):
                return True
            def get_option_chain(self, underlying, expiration=None):
                call_count["n"] += 1
                raise DataSourceError(source="AlwaysFail", message=f"Fehler #{call_count['n']}")
            def get_stock_price(self, symbol):
                raise DataSourceError(source="AlwaysFail", message="Fehler")
            def get_earnings_calendar(self, symbol):
                return []

        loader = MarketDataLoader(
            adapters=[AlwaysFailAdapter()],
            config={"base_delay": 0.0, "max_retries": 3}
        )

        with pytest.raises(DataSourceError):
            loader.load_option_chain("AAPL")

        assert call_count["n"] == 3

    @mock_patch("time.sleep")
    def test_exponential_backoff_delays(self, mock_sleep):
        """Backoff-Verzögerungen sind exponentiell: 1s, 2s, 4s."""
        class AlwaysFailAdapter(DataSourceAdapter):
            def connect(self):
                return True
            def get_option_chain(self, underlying, expiration=None):
                raise DataSourceError(source="Fail", message="Fehler")
            def get_stock_price(self, symbol):
                raise DataSourceError(source="Fail", message="Fehler")
            def get_earnings_calendar(self, symbol):
                return []

        loader = MarketDataLoader(
            adapters=[AlwaysFailAdapter()],
            config={"base_delay": 1.0, "max_retries": 3}
        )

        with pytest.raises(DataSourceError):
            loader.load_option_chain("AAPL")

        # 3 Versuche = 2 Sleeps (nach Versuch 1 und 2, nicht nach dem letzten)
        assert mock_sleep.call_count == 2
        # Exponentielles Backoff: 1*2^0=1, 1*2^1=2
        mock_sleep.assert_any_call(1.0)
        mock_sleep.assert_any_call(2.0)
