"""PII detection and redaction using pure regex patterns."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class PIIFinding:
    pii_type: str
    value: str
    start: int
    end: int
    replacement: str


# Each entry: (type_name, compiled_pattern, replacement_string)
_PATTERNS: List[Tuple[str, re.Pattern, str]] = [
    (
        "EMAIL",
        re.compile(
            r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
            re.IGNORECASE,
        ),
        "[EMAIL REDACTED]",
    ),
    (
        "CREDIT_CARD",
        re.compile(
            r"\b(?:\d[ \-]?){13,15}\d\b",
        ),
        "[CARD-NUMBER REDACTED]",
    ),
    (
        "NHS_NUMBER",
        re.compile(
            r"\b\d{3}[\s\-]?\d{3}[\s\-]?\d{4}\b",
        ),
        "[NHS-NUMBER REDACTED]",
    ),
    (
        "NI_NUMBER",
        re.compile(
            r"\b[A-CEGHJ-PR-TW-Z]{1}[A-CEGHJ-NPR-TW-Z]{1}[\s]?\d{2}[\s]?\d{2}[\s]?\d{2}[\s]?[A-D]\b",
            re.IGNORECASE,
        ),
        "[NI-NUMBER REDACTED]",
    ),
    (
        "UK_PHONE",
        re.compile(
            r"(?:\+44|0)[\s\-]?(?:\d[\s\-]?){9,10}\d",
        ),
        "[PHONE REDACTED]",
    ),
    (
        "UK_POSTCODE",
        re.compile(
            r"\b[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}\b",
            re.IGNORECASE,
        ),
        "[POSTCODE REDACTED]",
    ),
    (
        "DATE_OF_BIRTH",
        re.compile(
            r"\b(?:0[1-9]|[12]\d|3[01])/(?:0[1-9]|1[0-2])/(?:19|20)\d{2}\b"
            r"|\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b",
        ),
        "[DATE REDACTED]",
    ),
    (
        "IP_ADDRESS",
        re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b",
        ),
        "[IP-ADDRESS REDACTED]",
    ),
]


def _valid_nhs_number(value: str) -> bool:
    """Apply the NHS number check digit (modulus 11), so any ten digits do not match."""
    digits = [int(c) for c in value if c.isdigit()]
    check = 11 - sum(d * w for d, w in zip(digits, range(10, 1, -1))) % 11
    return digits[9] == (0 if check == 11 else check)


def detect_pii(text: str) -> List[PIIFinding]:
    """Find all PII in text without modifying it.

    Returns a list of PIIFinding objects sorted by start position.
    """
    findings: List[PIIFinding] = []
    for pii_type, pattern, replacement in _PATTERNS:
        for match in pattern.finditer(text):
            if pii_type == "NHS_NUMBER" and not _valid_nhs_number(match.group()):
                continue
            findings.append(
                PIIFinding(
                    pii_type=pii_type,
                    value=match.group(),
                    start=match.start(),
                    end=match.end(),
                    replacement=replacement,
                )
            )
    findings.sort(key=lambda f: f.start)
    return findings


def redact_pii(text: str) -> Tuple[str, bool, List[PIIFinding]]:
    """Detect and redact PII from text.

    Returns:
        (redacted_text, pii_found: bool, findings: List[PIIFinding])

    When matches overlap, the whole combined span is replaced, so the end of
    the second match is not left behind.
    """
    findings = detect_pii(text)
    if not findings:
        return text, False, []

    result_parts: List[str] = []
    last_end = 0
    used_findings: List[PIIFinding] = []

    for finding in findings:
        if finding.start < last_end:
            last_end = max(last_end, finding.end)
            continue
        # Append text before this match
        result_parts.append(text[last_end : finding.start])
        # Append replacement
        result_parts.append(finding.replacement)
        last_end = finding.end
        used_findings.append(finding)

    # Append any trailing text
    result_parts.append(text[last_end:])

    return "".join(result_parts), True, used_findings
