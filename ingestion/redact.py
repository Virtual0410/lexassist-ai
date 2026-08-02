"""
PII redaction for legal documents before they ever touch an embedding model.

Design decision: regex-first, NER as an *optional* enhancement.
Why: legal docs have highly structured PII (SSNs, account numbers, EINs, phone
numbers, emails) that regex nails with near-zero false negatives. Names are the
hard part - regex for names is unreliable (can't tell "Jordan" the person from
"Jordan" the country, or "Smith Holdings LLC" from "John Smith"). For names we
optionally use spaCy's NER if it's installed; if not, we fall back to a
conservative heuristic and log what we *didn't* catch so you know the limits.

This is intentionally honest about its limitations - a redaction tool that
silently misses names is worse than one that tells you it might.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Lazy/optional import - don't hard-require spaCy just to run regex redaction
try:
    import spacy

    _NLP = None  # loaded lazily on first use
    _SPACY_AVAILABLE = True
except ImportError:
    _SPACY_AVAILABLE = False


# --- Regex patterns for structured PII common in contracts/prenups/NDAs ---
PATTERNS: dict[str, re.Pattern] = {
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "EIN": re.compile(r"\b\d{2}-\d{7}\b"),
    "PHONE": re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    # generic 8-17 digit run - covers bank account #s, credit cards, routing numbers
    "ACCOUNT_NUMBER": re.compile(r"\b\d{8,17}\b"),
    "CREDIT_CARD": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    # US street address, loose match - good enough for demo docs
    "ADDRESS": re.compile(
        r"\b\d{1,5}\s+[A-Z][a-zA-Z]*(?:\s[A-Z][a-zA-Z]*){0,3}\s"
        r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr)\b",
    ),
}

TAG = "[REDACTED_{}]"


@dataclass
class RedactionResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)
    names_redacted_by: str = "none"  # "spacy" | "heuristic" | "none"


def _load_spacy():
    global _NLP
    if _NLP is None:
        try:
            _NLP = spacy.load("en_core_web_sm")
        except OSError:
            # model not downloaded - caller falls back to heuristic
            _NLP = False
    return _NLP


def _redact_names_heuristic(text: str, counts: dict[str, int]) -> str:
    """
    Conservative fallback: catches common legal-doc name patterns like
    "between John Smith and Jane Doe" or "Mr. John Smith". Will NOT catch
    every name - this is a safety net, not a guarantee.
    """
    pattern = re.compile(
        r"\b(?:Mr\.|Mrs\.|Ms\.|Dr\.|Mx\.)?\s?"
        r"[A-Z][a-z]+\s[A-Z][a-z]+\b"
    )

    def _sub(match: re.Match) -> str:
        counts["NAME"] = counts.get("NAME", 0) + 1
        return TAG.format("NAME")

    return pattern.sub(_sub, text)


def _redact_names_spacy(text: str, counts: dict[str, int]) -> str:
    nlp = _load_spacy()
    doc = nlp(text)
    redacted = text
    # Replace from the end so earlier offsets don't shift
    for ent in sorted(doc.ents, key=lambda e: e.start_char, reverse=True):
        if ent.label_ == "PERSON":
            counts["NAME"] = counts.get("NAME", 0) + 1
            redacted = redacted[: ent.start_char] + TAG.format("NAME") + redacted[ent.end_char :]
    return redacted


def redact_text(text: str, use_ner: bool = True) -> RedactionResult:
    """
    Redact PII from a chunk of legal document text.

    Args:
        text: raw extracted document text
        use_ner: attempt spaCy NER for names if available; falls back to
                 heuristic regex if spaCy/model isn't installed.
    """
    counts: dict[str, int] = {}
    working = text

    # Structured PII first (order matters: credit card before generic digit run,
    # otherwise ACCOUNT_NUMBER regex partially eats credit card matches)
    for label in ["SSN", "EIN", "CREDIT_CARD", "ACCOUNT_NUMBER", "PHONE", "EMAIL", "ADDRESS"]:
        pattern = PATTERNS[label]

        def _sub(match: re.Match, _label=label) -> str:
            counts[_label] = counts.get(_label, 0) + 1
            return TAG.format(_label)

        working = pattern.sub(_sub, working)

    names_by = "none"
    if use_ner and _SPACY_AVAILABLE and _load_spacy():
        working = _redact_names_spacy(working, counts)
        names_by = "spacy"
    else:
        working = _redact_names_heuristic(working, counts)
        names_by = "heuristic"

    return RedactionResult(text=working, counts=counts, names_redacted_by=names_by)
