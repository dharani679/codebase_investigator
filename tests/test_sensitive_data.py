import pytest

from app.sensitive_data import redact_sensitive_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("api_key=AIza" + "A" * 32, "api_key=[REDACTED]"),
        ('password="not-a-real-password"', 'password=[REDACTED]'),
        ("access_token=fake-access-token-value", "access_token=[REDACTED]"),
        (
            "before\n-----BEGIN PRIVATE KEY-----\nfake-key\n"
            "-----END PRIVATE KEY-----\nafter",
            "before\n[REDACTED]\nafter",
        ),
        (
            "User asks where startup is configured.",
            "User asks where startup is configured.",
        ),
    ],
)
def test_redact_sensitive_text(text, expected):
    assert redact_sensitive_text(text) == expected
