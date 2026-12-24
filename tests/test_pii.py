"""Tests for PII detection and redaction."""
from __future__ import annotations

import pytest

from app.pii import detect_pii, redact_pii


class TestDetectPII:
    def test_detects_email(self):
        findings = detect_pii("Contact me at john.doe@example.com for details.")
        assert any(f.pii_type == "EMAIL" for f in findings)

    def test_detects_nhs_number(self):
        findings = detect_pii("NHS number: 943 476 5919")
        assert any(f.pii_type == "NHS_NUMBER" for f in findings)

    def test_detects_uk_phone(self):
        findings = detect_pii("Call us on 07700 900123")
        assert any(f.pii_type == "UK_PHONE" for f in findings)

    def test_detects_postcode(self):
        findings = detect_pii("Our address is EC1A 1BB London")
        assert any(f.pii_type == "UK_POSTCODE" for f in findings)

    def test_no_pii_in_clean_text(self):
        findings = detect_pii("The annual leave policy allows 25 days per year.")
        assert len(findings) == 0

    def test_detects_ni_number(self):
        findings = detect_pii("NI number AB 12 34 56 C")
        assert any(f.pii_type == "NI_NUMBER" for f in findings)

    def test_detects_date_of_birth_slash(self):
        findings = detect_pii("Date of birth: 15/06/1990")
        assert any(f.pii_type == "DATE_OF_BIRTH" for f in findings)

    def test_detects_date_of_birth_iso(self):
        findings = detect_pii("Born on 1990-06-15")
        assert any(f.pii_type == "DATE_OF_BIRTH" for f in findings)

    def test_detects_ip_address(self):
        findings = detect_pii("Server at 192.168.1.1 is unreachable")
        assert any(f.pii_type == "IP_ADDRESS" for f in findings)

    def test_detects_credit_card(self):
        findings = detect_pii("Card number 4111 1111 1111 1111 declined")
        assert any(f.pii_type == "CREDIT_CARD" for f in findings)


class TestRedactPII:
    def test_redacts_email(self):
        text = "Email me at alice@acme.com"
        redacted, found, findings = redact_pii(text)
        assert "[EMAIL REDACTED]" in redacted
        assert "alice@acme.com" not in redacted
        assert found is True

    def test_no_redaction_on_clean_text(self):
        text = "The product FAQ is publicly available."
        redacted, found, findings = redact_pii(text)
        assert redacted == text
        assert found is False
        assert findings == []

    def test_multiple_pii_redacted(self):
        text = "Call 07700 900123 or email test@example.com"
        redacted, found, findings = redact_pii(text)
        assert "07700 900123" not in redacted
        assert "test@example.com" not in redacted
        assert "[PHONE REDACTED]" in redacted
        assert "[EMAIL REDACTED]" in redacted

    def test_handles_overlapping_patterns(self):
        # Should not raise and should produce a valid string
        text = "Date: 01/01/2024, NHS: 943 476 5919"
        redacted, found, findings = redact_pii(text)
        assert isinstance(redacted, str)
        assert found is True

    def test_returns_findings_list(self):
        text = "Contact: alice@acme.com"
        redacted, found, findings = redact_pii(text)
        assert len(findings) >= 1
        assert findings[0].pii_type == "EMAIL"

    def test_ip_address_redacted(self):
        text = "Connecting to 10.0.0.1 from 192.168.1.50"
        redacted, found, findings = redact_pii(text)
        assert "10.0.0.1" not in redacted
        assert "[IP-ADDRESS REDACTED]" in redacted


class TestNHSCheckDigit:
    def test_ten_digits_with_a_wrong_check_digit_are_not_an_nhs_number(self):
        assert not any(f.pii_type == "NHS_NUMBER" for f in detect_pii("Order 943 476 5918"))

    def test_check_digit_that_would_be_ten_is_never_valid(self):
        # 400 000 008 needs a check value of 10, which no single digit can be.
        for d in range(10):
            findings = detect_pii(f"Ref 400000008{d}")
            assert not any(f.pii_type == "NHS_NUMBER" for f in findings)


class TestOverlap:
    def test_end_of_an_overlapping_match_is_not_left_behind(self):
        # The card pattern takes "0800 111 2222 1990", which cuts into the date.
        redacted, _, _ = redact_pii("0800 111 2222 1990-06-15")
        assert not any(c.isdigit() for c in redacted), redacted
