"""Conversational AI for Misinformation Detection: Evidence-grounded misinformation detection for Indian government schemes."""

from .signals import (
    check_claim_mismatches,
    eligibility_mismatch,
    extract_amounts,
    extract_numbers,
    numeric_mismatch,
)

__all__ = [
    "extract_numbers",
    "numeric_mismatch",
    "eligibility_mismatch",
    "extract_amounts",
    "check_claim_mismatches",
]
