import pytest

from backend.core import secrets


def test_missing_credentials_lists_all_missing_vars(monkeypatch):
    for name in ("ANGEL_API_KEY", "ANGEL_CLIENT_CODE", "ANGEL_PIN", "ANGEL_TOTP_SECRET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(secrets, "load_env", lambda: None)   # don't let a real .env leak into this test
    with pytest.raises(secrets.MissingCredentials, match="ANGEL_API_KEY"):
        secrets.get_angel_credentials()


def test_get_angel_credentials_reads_all_four(monkeypatch):
    monkeypatch.setattr(secrets, "load_env", lambda: None)
    monkeypatch.setenv("ANGEL_API_KEY", "key123")
    monkeypatch.setenv("ANGEL_CLIENT_CODE", "C123")
    monkeypatch.setenv("ANGEL_PIN", "1234")
    monkeypatch.setenv("ANGEL_TOTP_SECRET", "JBSWY3DPEHPK3PXP")
    creds = secrets.get_angel_credentials()
    assert creds.api_key == "key123" and creds.client_code == "C123"
    assert creds.pin == "1234" and creds.totp_secret == "JBSWY3DPEHPK3PXP"


def test_partial_credentials_reports_only_missing_ones(monkeypatch):
    monkeypatch.setattr(secrets, "load_env", lambda: None)
    monkeypatch.setenv("ANGEL_API_KEY", "key123")
    monkeypatch.delenv("ANGEL_CLIENT_CODE", raising=False)
    monkeypatch.delenv("ANGEL_PIN", raising=False)
    monkeypatch.delenv("ANGEL_TOTP_SECRET", raising=False)
    with pytest.raises(secrets.MissingCredentials) as exc_info:
        secrets.get_angel_credentials()
    msg = str(exc_info.value)
    assert "ANGEL_CLIENT_CODE" in msg and "ANGEL_PIN" in msg and "ANGEL_API_KEY" not in msg
