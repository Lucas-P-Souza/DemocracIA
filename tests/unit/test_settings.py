import pytest

from democracia.settings import Settings


def test_cors_origins_accept_a_comma_separated_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_CORS_ORIGINS", "https://democracia.example, https://www.example.org")
    assert Settings(_env_file=None).api_cors_origins == [
        "https://democracia.example",
        "https://www.example.org",
    ]


def test_cors_origins_accept_a_json_array(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_CORS_ORIGINS", '["https://democracia.example"]')
    assert Settings(_env_file=None).api_cors_origins == ["https://democracia.example"]


def test_cors_origins_accept_a_single_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_CORS_ORIGINS", "https://democracia.example")
    assert Settings(_env_file=None).api_cors_origins == ["https://democracia.example"]
