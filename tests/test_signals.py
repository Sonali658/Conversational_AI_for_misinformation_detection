"""Unit tests for deterministic verification signals and ordered decision cascade."""

from scheme_verify.pipeline import evaluate_decision_cascade
from scheme_verify.signals import (
    check_claim_mismatches,
    eligibility_mismatch,
    extract_amounts,
    extract_numbers,
    numeric_mismatch,
)


def test_indian_number_normalization() -> None:
    assert extract_numbers("assistance of rs 1,10,000 in 3 stages") == {"110000", "3"}
    assert extract_numbers("assistance of rs 1 10 000 in 3 stages") == {"110000", "3"}


def test_numeric_mismatch_detects_tampering() -> None:
    official = "odisha gopabandhu sikhya sahayata yojana provides annual assistance of rs 20 000"
    genuine = "odisha gopabandhu sikhya sahayata yojana provides annual assistance of rs 20,000"
    tampered = "odisha gopabandhu sikhya sahayata yojana provides annual assistance of rs 50,000"
    assert numeric_mismatch(genuine, official) is False
    assert numeric_mismatch(tampered, official) is True


def test_education_word_boundary() -> None:
    # 'graduate' must NOT falsely match inside 'postgraduate'
    assert eligibility_mismatch("for postgraduate students", "for postgraduate students") is False
    assert eligibility_mismatch("for undergraduate students", "for postgraduate students") is True


def test_amount_extraction_and_scam_bait() -> None:
    assert extract_amounts("get ₹50,000 or Rs. 20 000") == {50000.0, 20000.0}
    mismatches = check_claim_mismatches(
        "register now on whatsapp and share otp on this link",
        "official scholarship scheme",
    )
    assert any("phishing/scam" in m.lower() for m in mismatches)


def test_decision_cascade_priority_rules() -> None:
    # R1: Distance > 1.10
    v, r, _ = evaluate_decision_cascade(1.25, "Genuine", "s", False, [], False, "entailment")
    assert (v, r) == ("Fake", "R1")

    # R2: Known Fake overrides entailment
    v, r, _ = evaluate_decision_cascade(0.12, "Fake", "pm free gold coin scheme", False, [], False, "entailment")
    assert (v, r) == ("Fake", "R2")

    # R3: Numeric mismatch
    v, r, _ = evaluate_decision_cascade(0.20, "Genuine", "s", True, [], False, "entailment")
    assert (v, r) == ("Fake", "R3")

    # R5: NLI contradiction (e.g. minority -> majority)
    v, r, _ = evaluate_decision_cascade(0.15, "Genuine", "s", False, [], False, "contradiction")
    assert (v, r) == ("Fake", "R5")

    # R6: Genuine acceptance
    v, r, _ = evaluate_decision_cascade(0.18, "Genuine", "s", False, [], False, "entailment")
    assert (v, r) == ("Genuine", "R6")
