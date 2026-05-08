"""Unit-Tests für PlatformConfig.load() mit Validierung und Fallback."""

import os
import tempfile
from pathlib import Path

import pytest
import yaml

from models.config_models import PlatformConfig, StrategyConfig


@pytest.fixture
def valid_config_data():
    """Gültige Konfigurationsdaten als Dictionary."""
    return {
        "platform": {"version": "1.0.0", "data_path": "data/", "model_path": "data/models/"},
        "underlyings": ["AAPL", "MSFT", "SPY"],
        "strategies": {
            "covered_call": {
                "min_iv_rank": 25,
                "min_delta": 0.15,
                "max_delta": 0.30,
                "min_dte": 20,
                "max_dte": 45,
            },
        },
        "risk": {
            "margin_threshold": 0.80,
            "var_threshold": 0.05,
            "max_position_size_pct": 0.10,
        },
        "data_sources": {
            "finnhub": {"enabled": True},
        },
    }


@pytest.fixture
def valid_yaml_file(valid_config_data, tmp_path):
    """Erstellt eine gültige YAML-Konfigurationsdatei."""
    config_file = tmp_path / "config.yaml"
    with open(config_file, "w", encoding="utf-8") as f:
        yaml.dump(valid_config_data, f)
    return config_file


@pytest.fixture
def env_file(tmp_path):
    """Erstellt eine .env-Datei mit Testdaten."""
    env_path = tmp_path / ".env"
    env_path.write_text(
        "FINNHUB_API_KEY=test_finnhub_key_123\n"
        "POLYGON_API_KEY=test_polygon_key_456\n"
        "IB_HOST=192.168.1.100\n"
        "IB_PORT=7496\n"
        "IB_CLIENT_ID=2\n"
    )
    return env_path


class TestPlatformConfigLoad:
    """Tests für PlatformConfig.load()."""

    def test_load_valid_yaml(self, valid_yaml_file):
        """Lädt eine gültige YAML-Datei erfolgreich."""
        config = PlatformConfig.load(config_path=valid_yaml_file)
        assert config.underlyings == ["AAPL", "MSFT", "SPY"]
        assert "covered_call" in config.strategies
        assert config.strategies["covered_call"].min_iv_rank == 25
        assert config.risk_thresholds["margin_threshold"] == 0.80

    def test_load_nonexistent_file_returns_defaults(self, tmp_path):
        """Nicht existierende Datei gibt Standardkonfiguration zurück."""
        config = PlatformConfig.load(config_path=tmp_path / "nonexistent.yaml")
        # Should not raise, returns config with defaults from from_dict({})
        assert isinstance(config, PlatformConfig)

    def test_load_invalid_yaml_returns_defaults(self, tmp_path):
        """Ungültige YAML-Datei gibt Standardkonfiguration zurück."""
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text("{{invalid: yaml: [[[")
        config = PlatformConfig.load(config_path=bad_yaml)
        assert isinstance(config, PlatformConfig)

    def test_load_with_env_file(self, valid_yaml_file, env_file):
        """Umgebungsvariablen aus .env-Datei werden integriert."""
        config = PlatformConfig.load(config_path=valid_yaml_file, env_path=env_file)
        # Finnhub API key should be loaded from env
        assert config.data_sources.get("finnhub", {}).get("api_key") == "test_finnhub_key_123"

    def test_load_env_overrides_ib_connection(self, valid_config_data, tmp_path, env_file):
        """IB-Verbindungsparameter werden aus Umgebungsvariablen überschrieben."""
        valid_config_data["data_sources"]["interactive_brokers"] = {
            "enabled": True,
            "host": "127.0.0.1",
            "port": 7497,
            "client_id": 1,
        }
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w", encoding="utf-8") as f:
            yaml.dump(valid_config_data, f)

        config = PlatformConfig.load(config_path=config_file, env_path=env_file)
        ib = config.data_sources["interactive_brokers"]
        assert ib["host"] == "192.168.1.100"
        assert ib["port"] == 7496
        assert ib["client_id"] == 2

    def test_load_polygon_api_key_from_env(self, valid_config_data, tmp_path, env_file):
        """Polygon API-Key wird aus Umgebungsvariablen geladen."""
        valid_config_data["data_sources"]["polygon"] = {"enabled": False}
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w", encoding="utf-8") as f:
            yaml.dump(valid_config_data, f)

        config = PlatformConfig.load(config_path=config_file, env_path=env_file)
        assert config.data_sources["polygon"]["api_key"] == "test_polygon_key_456"


class TestPlatformConfigFallback:
    """Tests für Fallback-Verhalten bei ungültigen Konfigurationswerten."""

    def test_fallback_invalid_strategy_uses_defaults(self, tmp_path):
        """Ungültige Strategie wird durch Standardwerte ersetzt."""
        data = {
            "underlyings": ["AAPL"],
            "strategies": {
                "bad_strategy": {
                    "min_iv_rank": -10,  # Invalid: negative
                    "min_delta": 0.50,
                    "max_delta": 0.10,  # Invalid: max < min
                },
            },
            "risk": {"margin_threshold": 0.80, "var_threshold": 0.05},
        }
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w", encoding="utf-8") as f:
            yaml.dump(data, f)

        config = PlatformConfig.load(config_path=config_file)
        # Strategy should be replaced with defaults
        assert config.strategies["bad_strategy"].min_iv_rank == 25
        assert config.strategies["bad_strategy"].min_delta == 0.10
        assert config.strategies["bad_strategy"].max_delta == 0.30

    def test_fallback_invalid_margin_threshold(self, tmp_path):
        """Ungültiger margin_threshold wird auf 0.80 zurückgesetzt."""
        data = {
            "underlyings": ["AAPL"],
            "strategies": {},
            "risk": {"margin_threshold": 1.5, "var_threshold": 0.05},
        }
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w", encoding="utf-8") as f:
            yaml.dump(data, f)

        config = PlatformConfig.load(config_path=config_file)
        assert config.risk_thresholds["margin_threshold"] == 0.80

    def test_fallback_invalid_var_threshold(self, tmp_path):
        """Ungültiger var_threshold wird auf 0.05 zurückgesetzt."""
        data = {
            "underlyings": ["AAPL"],
            "strategies": {},
            "risk": {"margin_threshold": 0.80, "var_threshold": -0.1},
        }
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w", encoding="utf-8") as f:
            yaml.dump(data, f)

        config = PlatformConfig.load(config_path=config_file)
        assert config.risk_thresholds["var_threshold"] == 0.05

    def test_fallback_empty_underlyings(self, tmp_path):
        """Leere Underlyings-Liste wird mit Fallback-Wert ersetzt."""
        data = {
            "underlyings": [],
            "strategies": {},
            "risk": {"margin_threshold": 0.80, "var_threshold": 0.05},
        }
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w", encoding="utf-8") as f:
            yaml.dump(data, f)

        config = PlatformConfig.load(config_path=config_file)
        assert len(config.underlyings) > 0
        assert "SPY" in config.underlyings

    def test_fallback_preserves_valid_strategies(self, tmp_path):
        """Gültige Strategien bleiben bei Fallback erhalten."""
        data = {
            "underlyings": ["AAPL"],
            "strategies": {
                "good_strategy": {
                    "min_iv_rank": 30,
                    "min_delta": 0.15,
                    "max_delta": 0.25,
                    "min_dte": 20,
                    "max_dte": 45,
                },
                "bad_strategy": {
                    "min_iv_rank": -5,
                    "min_delta": 0.10,
                    "max_delta": 0.30,
                },
            },
            "risk": {"margin_threshold": 0.80, "var_threshold": 0.05},
        }
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w", encoding="utf-8") as f:
            yaml.dump(data, f)

        config = PlatformConfig.load(config_path=config_file)
        # Good strategy preserved
        assert config.strategies["good_strategy"].min_iv_rank == 30
        assert config.strategies["good_strategy"].min_delta == 0.15
        # Bad strategy replaced with defaults
        assert config.strategies["bad_strategy"].min_iv_rank == 25

    def test_load_valid_config_no_fallback_needed(self, valid_yaml_file):
        """Gültige Konfiguration benötigt keinen Fallback."""
        config = PlatformConfig.load(config_path=valid_yaml_file)
        errors = config.validate()
        assert errors == []

    def test_fallback_negative_dte(self, tmp_path):
        """Negative DTE-Werte in Strategie werden durch Fallback korrigiert."""
        data = {
            "underlyings": ["AAPL"],
            "strategies": {
                "bad_dte": {
                    "min_iv_rank": 25,
                    "min_dte": -5,
                    "max_dte": 45,
                },
            },
            "risk": {"margin_threshold": 0.80, "var_threshold": 0.05},
        }
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w", encoding="utf-8") as f:
            yaml.dump(data, f)

        config = PlatformConfig.load(config_path=config_file)
        # Strategy with negative DTE should be replaced with defaults
        assert config.strategies["bad_dte"].min_dte >= 0


class TestPlatformConfigLoadDefaultFile:
    """Tests für das Laden der Standard-Konfigurationsdatei."""

    def test_load_default_config_yaml(self):
        """Lädt die Standard-Konfigurationsdatei config/default_config.yaml."""
        config = PlatformConfig.load()
        assert "AAPL" in config.underlyings
        assert "covered_call" in config.strategies
        assert config.strategies["covered_call"].min_iv_rank == 25
        assert config.risk_thresholds["margin_threshold"] == 0.80
        assert config.risk_thresholds["var_threshold"] == 0.05

    def test_default_config_validates_successfully(self):
        """Die Standard-Konfigurationsdatei ist vollständig gültig."""
        config = PlatformConfig.load()
        errors = config.validate()
        assert errors == []


class TestEnvironmentVariableIntegration:
    """Tests für die Integration von Umgebungsvariablen."""

    def test_env_override_with_invalid_port(self, valid_config_data, tmp_path, monkeypatch):
        """Ungültiger IB_PORT-Wert wird ignoriert."""
        valid_config_data["data_sources"]["interactive_brokers"] = {
            "enabled": True,
            "host": "127.0.0.1",
            "port": 7497,
        }
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w", encoding="utf-8") as f:
            yaml.dump(valid_config_data, f)

        monkeypatch.setenv("IB_PORT", "not_a_number")
        # Create empty .env so dotenv doesn't override
        env_file = tmp_path / ".env"
        env_file.write_text("")

        config = PlatformConfig.load(config_path=config_file, env_path=env_file)
        # Port should remain at original value from YAML
        assert config.data_sources["interactive_brokers"]["port"] == 7497

    def test_env_override_with_invalid_client_id(self, valid_config_data, tmp_path, monkeypatch):
        """Ungültiger IB_CLIENT_ID-Wert wird ignoriert."""
        valid_config_data["data_sources"]["interactive_brokers"] = {
            "enabled": True,
            "client_id": 1,
        }
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w", encoding="utf-8") as f:
            yaml.dump(valid_config_data, f)

        monkeypatch.setenv("IB_CLIENT_ID", "abc")
        env_file = tmp_path / ".env"
        env_file.write_text("")

        config = PlatformConfig.load(config_path=config_file, env_path=env_file)
        assert config.data_sources["interactive_brokers"]["client_id"] == 1
