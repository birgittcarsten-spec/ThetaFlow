"""Unit-Tests für den SerializationService."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from utils.serialization import DataEnvelope, SerializationService


@pytest.fixture
def sample_dataframe():
    """Erstellt ein Beispiel-DataFrame für Tests."""
    return pd.DataFrame(
        {
            "underlying": ["AAPL", "MSFT", "SPY"],
            "strike": [190.0, 380.0, 450.0],
            "bid": [2.45, 3.10, 5.20],
            "ask": [2.55, 3.20, 5.30],
            "dte": [32, 25, 40],
        }
    )


@pytest.fixture
def sample_envelope(sample_dataframe):
    """Erstellt ein Beispiel-DataEnvelope für Tests."""
    return DataEnvelope(
        data=sample_dataframe,
        timestamp=datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc),
        version="1.0.0",
        data_type="option_chain",
    )


@pytest.fixture
def service(tmp_path):
    """Erstellt einen SerializationService mit temporärem Verzeichnis."""
    return SerializationService(base_path=tmp_path, version="1.0.0")


class TestDataEnvelope:
    """Tests für die DataEnvelope Dataclass."""

    def test_creation(self, sample_dataframe):
        envelope = DataEnvelope(
            data=sample_dataframe,
            timestamp=datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc),
            version="1.0.0",
            data_type="option_chain",
        )
        assert envelope.data_type == "option_chain"
        assert envelope.version == "1.0.0"
        assert len(envelope.data) == 3

    def test_various_data_types(self, sample_dataframe):
        for data_type in ("option_chain", "greeks", "backtest_result"):
            envelope = DataEnvelope(
                data=sample_dataframe,
                timestamp=datetime.now(timezone.utc),
                version="2.0.0",
                data_type=data_type,
            )
            assert envelope.data_type == data_type


class TestSerializationServiceJSON:
    """Tests für JSON-Serialisierung."""

    def test_serialize_creates_json_file(self, service, sample_envelope):
        path = service.serialize(sample_envelope, format="json")
        assert path.exists()
        assert path.suffix == ".json"

    def test_json_contains_metadata(self, service, sample_envelope):
        path = service.serialize(sample_envelope, format="json")
        with open(path, "r") as f:
            content = json.load(f)

        assert "metadata" in content
        assert content["metadata"]["version"] == "1.0.0"
        assert content["metadata"]["data_type"] == "option_chain"
        assert content["metadata"]["schema_version"] == "1"
        assert "timestamp" in content["metadata"]

    def test_json_contains_data(self, service, sample_envelope):
        path = service.serialize(sample_envelope, format="json")
        with open(path, "r") as f:
            content = json.load(f)

        assert "data" in content
        assert len(content["data"]) == 3
        assert content["data"][0]["underlying"] == "AAPL"

    def test_json_round_trip(self, service, sample_envelope):
        path = service.serialize(sample_envelope, format="json")
        result = service.deserialize(path)

        assert result.data_type == sample_envelope.data_type
        assert result.version == sample_envelope.version
        assert result.timestamp == sample_envelope.timestamp
        pd.testing.assert_frame_equal(result.data, sample_envelope.data)


class TestSerializationServiceParquet:
    """Tests für Parquet-Serialisierung."""

    def test_serialize_creates_parquet_file(self, service, sample_envelope):
        path = service.serialize(sample_envelope, format="parquet")
        assert path.exists()
        assert path.suffix == ".parquet"

    def test_parquet_contains_metadata(self, service, sample_envelope):
        path = service.serialize(sample_envelope, format="parquet")
        table = pq.read_table(path)
        metadata = table.schema.metadata

        assert b"version" in metadata
        assert metadata[b"version"] == b"1.0.0"
        assert metadata[b"data_type"] == b"option_chain"
        assert metadata[b"schema_version"] == b"1"
        assert b"timestamp" in metadata

    def test_parquet_round_trip(self, service, sample_envelope):
        path = service.serialize(sample_envelope, format="parquet")
        result = service.deserialize(path)

        assert result.data_type == sample_envelope.data_type
        assert result.version == sample_envelope.version
        assert result.timestamp == sample_envelope.timestamp
        pd.testing.assert_frame_equal(result.data, sample_envelope.data)


class TestSerializationServiceAutoMetadata:
    """Tests für automatische Metadaten-Ergänzung."""

    def test_auto_timestamp(self, service, sample_dataframe):
        envelope = DataEnvelope(
            data=sample_dataframe,
            timestamp=None,
            version="1.0.0",
            data_type="greeks",
        )
        path = service.serialize(envelope, format="json")
        result = service.deserialize(path)

        assert result.timestamp is not None
        # Timestamp sollte kürzlich sein (innerhalb der letzten Minute)
        delta = datetime.now(timezone.utc) - result.timestamp.replace(tzinfo=timezone.utc)
        assert delta.total_seconds() < 60

    def test_auto_version(self, service, sample_dataframe):
        envelope = DataEnvelope(
            data=sample_dataframe,
            timestamp=datetime.now(timezone.utc),
            version="",
            data_type="greeks",
        )
        path = service.serialize(envelope, format="json")
        result = service.deserialize(path)

        assert result.version == "1.0.0"  # Service default version


class TestSerializationServiceErrors:
    """Tests für Fehlerbehandlung."""

    def test_invalid_format_raises_error(self, service, sample_envelope):
        with pytest.raises(ValueError, match="Ungültiges Format"):
            service.serialize(sample_envelope, format="csv")

    def test_file_not_found_raises_error(self, service):
        with pytest.raises(FileNotFoundError):
            service.deserialize(Path("/nonexistent/file.json"))

    def test_unknown_extension_raises_error(self, service, tmp_path):
        fake_file = tmp_path / "data.csv"
        fake_file.write_text("test")
        with pytest.raises(ValueError, match="Unbekanntes Dateiformat"):
            service.deserialize(fake_file)


class TestSerializationServiceFilename:
    """Tests für Dateinamen-Generierung."""

    def test_filename_contains_data_type(self, service, sample_envelope):
        path = service.serialize(sample_envelope, format="json")
        assert "option_chain" in path.name

    def test_filename_contains_timestamp(self, service, sample_envelope):
        path = service.serialize(sample_envelope, format="parquet")
        assert "20240115" in path.name

    def test_creates_base_directory(self, tmp_path, sample_envelope):
        nested_path = tmp_path / "deep" / "nested" / "dir"
        service = SerializationService(base_path=nested_path)
        path = service.serialize(sample_envelope, format="json")
        assert path.exists()
        assert nested_path.exists()
