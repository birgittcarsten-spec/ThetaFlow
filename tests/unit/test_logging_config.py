"""Unit-Tests für utils/logging_config.py."""

import logging

from utils.logging_config import (
    DEFAULT_FORMAT,
    LOGGING_CONFIG,
    get_logger,
    setup_logging,
)


class TestLoggingConfig:
    """Tests für die Logging-Konfiguration."""

    def test_logging_config_contains_all_modules(self):
        """Alle erwarteten Module sind in LOGGING_CONFIG definiert."""
        expected_modules = [
            "market_data_loader",
            "greeks_engine",
            "volatility_engine",
            "probability_engine",
            "strategy_engine",
            "ai_ranking_engine",
            "risk_analyzer",
            "backtesting_engine",
        ]
        for module in expected_modules:
            assert module in LOGGING_CONFIG

    def test_logging_config_levels_are_valid(self):
        """Alle konfigurierten Levels sind gültige Python-Logging-Levels."""
        valid_levels = {logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL}
        for module, level in LOGGING_CONFIG.items():
            assert level in valid_levels, f"Ungültiger Level für {module}: {level}"

    def test_setup_logging_sets_root_level(self):
        """setup_logging setzt den Root-Logger-Level korrekt."""
        setup_logging(level=logging.DEBUG)
        root = logging.getLogger()
        assert root.level == logging.DEBUG

    def test_setup_logging_sets_module_levels(self):
        """setup_logging setzt modulspezifische Levels."""
        setup_logging()
        for module_name, expected_level in LOGGING_CONFIG.items():
            logger = logging.getLogger(module_name)
            assert logger.level == expected_level

    def test_get_logger_returns_configured_logger(self):
        """get_logger gibt einen Logger mit dem konfigurierten Level zurück."""
        setup_logging()
        logger = get_logger("greeks_engine")
        assert logger.level == logging.WARNING

    def test_get_logger_unknown_module_uses_root_level(self):
        """get_logger für unbekannte Module verwendet den Root-Level."""
        setup_logging(level=logging.INFO)
        logger = get_logger("unknown_module")
        # Unbekannte Module haben keinen explizit gesetzten Level
        assert logger.level == logging.NOTSET or logger.getEffectiveLevel() == logging.INFO

    def test_setup_logging_clears_existing_handlers(self):
        """setup_logging entfernt vorhandene Handler, um Duplikate zu vermeiden."""
        setup_logging()
        setup_logging()
        root = logging.getLogger()
        assert len(root.handlers) == 1
