"""
Privacy / PII-masking tests for the optional AI layer.

Verifies that values which look like PII are redacted before they could be sent
to an LLM provider, so the "AI on" path never silently ships obvious PII.

Run:  pytest tests/test_privacy.py -v
"""

from app.services.privacy import (
    mask_value, mask_column_sample, looks_like_pii_column,
)


def test_email_is_masked():
    assert "@" not in mask_value("john.doe@example.com")
    assert "«email»" in mask_value("contact john.doe@example.com please")


def test_long_id_is_masked():
    assert mask_value("123456789012") == "«id»"


def test_card_like_is_masked():
    masked = mask_value("4111 1111 1111 1111")
    assert "4111" not in masked


def test_pii_named_column_redacts_all_values():
    out = mask_column_sample("email", ["a@b.com", "c@d.org"])
    assert out == ["«redacted»", "«redacted»"]


def test_pii_named_column_variants_detected():
    for name in ("Email", "user_email", "PhoneNumber", "ssn", "full_name", "Address"):
        assert looks_like_pii_column(name) is True


def test_non_pii_column_passes_clean_values():
    out = mask_column_sample("price", ["100", "200", "300"])
    assert out == ["100", "200", "300"]


def test_non_pii_column_still_scrubs_value_level_pii():
    # Column name is innocuous, but a value contains an email -> still masked.
    out = mask_column_sample("notes", ["call me at bob@x.com"])
    assert "@" not in out[0]
