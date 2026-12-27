import pytest
from src.config.settings import Settings


def test_parse_temperature_range_none():
    assert Settings.parse_temperature_range(None) is None


def test_parse_temperature_range_empty():
    assert Settings.parse_temperature_range("") is None
    assert Settings.parse_temperature_range("   ") is None


def test_parse_temperature_range_single_value():
    result = Settings.parse_temperature_range("0.2")
    assert result == (0.2, 0.2)


def test_parse_temperature_range_single_value_zero():
    result = Settings.parse_temperature_range("0.0")
    assert result == (0.0, 0.0)


def test_parse_temperature_range_single_value_max():
    result = Settings.parse_temperature_range("2.0")
    assert result == (2.0, 2.0)


def test_parse_temperature_range_range():
    result = Settings.parse_temperature_range("0.2-0.5")
    assert result == (0.2, 0.5)


def test_parse_temperature_range_range_with_spaces():
    result = Settings.parse_temperature_range(" 0.2 - 0.5 ")
    assert result == (0.2, 0.5)


def test_parse_temperature_range_invalid_reversed():
    with pytest.raises(ValueError):
        Settings.parse_temperature_range("0.5-0.2")


def test_parse_temperature_range_out_of_bounds_high():
    with pytest.raises(ValueError):
        Settings.parse_temperature_range("3.0")


def test_parse_temperature_range_out_of_bounds_negative():
    with pytest.raises(ValueError):
        Settings.parse_temperature_range("-0.5")


def test_parse_temperature_range_invalid_format():
    with pytest.raises(ValueError):
        Settings.parse_temperature_range("abc")


def test_parse_temperature_range_invalid_range_format():
    with pytest.raises(ValueError):
        Settings.parse_temperature_range("0.2-abc")

from pydantic import ValidationError


def test_settings_rejects_g4f_provider():
    with pytest.raises(ValidationError, match="gpt4free is no longer available"):
        Settings(_env_file=None, LLM_PROVIDER="g4f")


@pytest.mark.parametrize(
    "field",
    [
        "LLM_MIND_PROVIDER", "LLM_ACTUATOR_PROVIDER", "LLM_WEAK_PROVIDER", "LLM_SENTIMENT_PROVIDER",
        "LLM_FALLBACK_PROVIDER", "LLM_MIND_FALLBACK_PROVIDER", "LLM_ACTUATOR_FALLBACK_PROVIDER",
        "LLM_WEAK_FALLBACK_PROVIDER", "LLM_SENTIMENT_FALLBACK_PROVIDER", "AOL_LLM_PROVIDER",
    ],
)
def test_settings_rejects_g4f_role_and_fallback_providers(field):
    with pytest.raises(ValidationError, match="gpt4free is no longer available"):
        Settings(_env_file=None, **{field: "g4f"})


@pytest.mark.parametrize("provider", ["", "ollama", "openai"])
def test_settings_accepts_supported_optional_providers(provider):
    s = Settings(_env_file=None, LLM_PROVIDER="ollama", LLM_FALLBACK_PROVIDER=provider)
    assert s.LLM_FALLBACK_PROVIDER == provider
