"""Unit tests for data preprocessing."""

from sentiment_api.data import clean_text


def test_clean_text_removes_noise() -> None:
    raw = "Check this out http://example.com @user #Awesome"
    cleaned = clean_text(raw)
    assert "http" not in cleaned
    assert "@user" not in cleaned
    assert cleaned == "check this out awesome"


def test_clean_text_handles_non_string() -> None:
    assert clean_text(None) == ""