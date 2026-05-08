"""Unit-Tests für utils/validators.py."""

from utils.validators import (
    ValidationResult,
    validate_dte,
    validate_iv,
    validate_option_params,
    validate_option_type,
    validate_spot,
    validate_strike,
)


class TestValidateSpot:
    """Tests für validate_spot."""

    def test_valid_spot(self):
        assert validate_spot(100.0) is None

    def test_valid_spot_integer(self):
        assert validate_spot(50) is None

    def test_zero_spot_invalid(self):
        error = validate_spot(0)
        assert error is not None
        assert "größer als 0" in error

    def test_negative_spot_invalid(self):
        error = validate_spot(-10.0)
        assert error is not None
        assert "größer als 0" in error

    def test_none_spot_invalid(self):
        error = validate_spot(None)
        assert error is not None
        assert "None" in error

    def test_string_spot_invalid(self):
        error = validate_spot("abc")
        assert error is not None
        assert "Zahl" in error


class TestValidateStrike:
    """Tests für validate_strike."""

    def test_valid_strike(self):
        assert validate_strike(150.0) is None

    def test_zero_strike_invalid(self):
        error = validate_strike(0)
        assert error is not None
        assert "größer als 0" in error

    def test_negative_strike_invalid(self):
        error = validate_strike(-5.0)
        assert error is not None
        assert "größer als 0" in error


class TestValidateDte:
    """Tests für validate_dte."""

    def test_valid_dte(self):
        assert validate_dte(30) is None

    def test_valid_dte_float(self):
        assert validate_dte(1.5) is None

    def test_zero_dte_invalid(self):
        error = validate_dte(0)
        assert error is not None
        assert "größer als 0" in error

    def test_negative_dte_invalid(self):
        error = validate_dte(-1)
        assert error is not None
        assert "größer als 0" in error


class TestValidateIv:
    """Tests für validate_iv."""

    def test_valid_iv(self):
        assert validate_iv(0.25) is None

    def test_valid_iv_high(self):
        assert validate_iv(1.5) is None

    def test_zero_iv_invalid(self):
        error = validate_iv(0)
        assert error is not None
        assert "größer als 0" in error

    def test_negative_iv_invalid(self):
        error = validate_iv(-0.1)
        assert error is not None
        assert "größer als 0" in error


class TestValidateOptionType:
    """Tests für validate_option_type."""

    def test_valid_call(self):
        assert validate_option_type("call") is None

    def test_valid_put(self):
        assert validate_option_type("put") is None

    def test_valid_call_uppercase(self):
        assert validate_option_type("Call") is None

    def test_invalid_type(self):
        error = validate_option_type("spread")
        assert error is not None
        assert "'call' oder 'put'" in error

    def test_none_type_invalid(self):
        error = validate_option_type(None)
        assert error is not None
        assert "None" in error


class TestValidateOptionParams:
    """Tests für validate_option_params."""

    def test_all_valid_params(self):
        result = validate_option_params(spot=100.0, strike=105.0, dte=30, iv=0.25)
        assert result.is_valid is True
        assert result.errors == []

    def test_all_valid_with_option_type(self):
        result = validate_option_params(
            spot=100.0, strike=105.0, dte=30, iv=0.25, option_type="put"
        )
        assert result.is_valid is True
        assert result.errors == []

    def test_single_invalid_param(self):
        result = validate_option_params(spot=-1.0, strike=105.0, dte=30, iv=0.25)
        assert result.is_valid is False
        assert len(result.errors) == 1

    def test_multiple_invalid_params(self):
        result = validate_option_params(spot=-1.0, strike=0, dte=-5, iv=-0.1)
        assert result.is_valid is False
        assert len(result.errors) == 4

    def test_invalid_option_type_included(self):
        result = validate_option_params(
            spot=100.0, strike=105.0, dte=30, iv=0.25, option_type="invalid"
        )
        assert result.is_valid is False
        assert len(result.errors) == 1

    def test_validation_result_dataclass(self):
        result = ValidationResult(is_valid=True, errors=[])
        assert result.is_valid is True
        assert result.errors == []
