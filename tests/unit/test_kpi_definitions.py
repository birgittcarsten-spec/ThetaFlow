"""Unit-Tests für Greek-KPI-Definitionen.

Validates: Requirements 2.5, 2.6
"""

import pytest

from utils.kpi_definitions import get_kpi_definition, get_all_kpi_definitions


class TestGetKpiDefinition:
    """Tests für get_kpi_definition()."""

    @pytest.mark.parametrize("greek_name", ["delta", "gamma", "theta", "vega", "rho"])
    def test_returns_definition_for_valid_greek(self, greek_name: str):
        """Jeder gültige Greek-Name liefert ein vollständiges Dictionary."""
        result = get_kpi_definition(greek_name)

        assert isinstance(result, dict)
        assert "name" in result
        assert "definition" in result
        assert "interpretation" in result
        assert "unit" in result
        assert "favorable_range" in result

    @pytest.mark.parametrize("greek_name", ["delta", "gamma", "theta", "vega", "rho"])
    def test_definition_is_non_empty_string(self, greek_name: str):
        """Die mathematische Definition ist ein nicht-leerer String."""
        result = get_kpi_definition(greek_name)
        assert isinstance(result["definition"], str)
        assert len(result["definition"]) > 50  # Substantielle Definition

    @pytest.mark.parametrize("greek_name", ["delta", "gamma", "theta", "vega", "rho"])
    def test_interpretation_is_non_empty_string(self, greek_name: str):
        """Die praxisbezogene Interpretation ist ein nicht-leerer String."""
        result = get_kpi_definition(greek_name)
        assert isinstance(result["interpretation"], str)
        assert len(result["interpretation"]) > 50  # Substantielle Interpretation

    @pytest.mark.parametrize("greek_name", ["delta", "gamma", "theta", "vega", "rho"])
    def test_favorable_range_has_min_and_max(self, greek_name: str):
        """Der günstige Wertebereich enthält min und max."""
        result = get_kpi_definition(greek_name)
        favorable = result["favorable_range"]
        assert "min" in favorable
        assert "max" in favorable
        assert isinstance(favorable["min"], (int, float))
        assert isinstance(favorable["max"], (int, float))

    def test_case_insensitive_lookup(self):
        """Lookup funktioniert case-insensitive."""
        result_lower = get_kpi_definition("delta")
        result_upper = get_kpi_definition("Delta")
        result_mixed = get_kpi_definition("DELTA")

        assert result_lower["name"] == result_upper["name"] == result_mixed["name"]

    def test_whitespace_trimming(self):
        """Führende/nachfolgende Leerzeichen werden entfernt."""
        result = get_kpi_definition("  delta  ")
        assert result["name"] == "Delta"

    def test_invalid_greek_raises_key_error(self):
        """Ungültiger Greek-Name wirft KeyError."""
        with pytest.raises(KeyError, match="Unbekannter Greek-KPI"):
            get_kpi_definition("invalid")

    def test_empty_string_raises_key_error(self):
        """Leerer String wirft KeyError."""
        with pytest.raises(KeyError, match="Unbekannter Greek-KPI"):
            get_kpi_definition("")

    def test_returned_dict_is_copy(self):
        """Rückgabe ist eine Kopie, keine Referenz auf interne Daten."""
        result1 = get_kpi_definition("delta")
        result1["name"] = "Modified"
        result2 = get_kpi_definition("delta")
        assert result2["name"] == "Delta"


class TestGetAllKpiDefinitions:
    """Tests für get_all_kpi_definitions()."""

    def test_returns_all_five_greeks(self):
        """Alle fünf Greeks sind enthalten."""
        result = get_all_kpi_definitions()
        assert len(result) == 5
        assert set(result.keys()) == {"delta", "gamma", "theta", "vega", "rho"}

    def test_each_entry_has_required_fields(self):
        """Jeder Eintrag enthält alle Pflichtfelder."""
        result = get_all_kpi_definitions()
        required_fields = {"name", "definition", "interpretation", "unit", "favorable_range"}

        for greek_name, definition in result.items():
            assert required_fields.issubset(definition.keys()), (
                f"{greek_name} fehlen Felder: {required_fields - set(definition.keys())}"
            )

    def test_returned_dicts_are_copies(self):
        """Rückgaben sind Kopien, keine Referenzen auf interne Daten."""
        result1 = get_all_kpi_definitions()
        result1["delta"]["name"] = "Modified"
        result2 = get_all_kpi_definitions()
        assert result2["delta"]["name"] == "Delta"

    def test_interpretation_mentions_stillhalter(self):
        """Interpretationen beziehen sich auf Stillhalter-Strategien."""
        result = get_all_kpi_definitions()
        for greek_name, definition in result.items():
            interpretation = definition["interpretation"].lower()
            assert any(
                keyword in interpretation
                for keyword in ["stillhalter", "optionsverkäufer", "verkäufer", "short"]
            ), f"{greek_name}: Interpretation erwähnt keine Stillhalter-Perspektive"
