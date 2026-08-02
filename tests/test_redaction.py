from ingestion.redact import redact_text


def test_redacts_ssn():
    result = redact_text("Employee SSN: 123-45-6789 is confidential.")
    assert "123-45-6789" not in result.text
    assert "[REDACTED_SSN]" in result.text
    assert result.counts.get("SSN") == 1


def test_redacts_email_and_phone():
    text = "Contact John at john.doe@example.com or 555-123-4567."
    result = redact_text(text)
    assert "john.doe@example.com" not in result.text
    assert "555-123-4567" not in result.text
    assert result.counts.get("EMAIL") == 1
    assert result.counts.get("PHONE") == 1


def test_redacts_account_number():
    result = redact_text("Wire funds to account number 00012345678.")
    assert "00012345678" not in result.text
    assert result.counts.get("ACCOUNT_NUMBER") == 1


def test_no_pii_leaves_text_unchanged():
    text = "This agreement is governed by the laws of the State of Delaware."
    result = redact_text(text)
    assert result.text == text
    assert result.counts == {}


def test_heuristic_name_redaction_fallback():
    # Force heuristic path (use_ner=False) regardless of whether spaCy is installed
    result = redact_text("This Agreement is between John Smith and Jane Doe.", use_ner=False)
    assert "John Smith" not in result.text
    assert "Jane Doe" not in result.text
    assert result.names_redacted_by == "heuristic"
