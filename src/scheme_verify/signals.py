"""Deterministic and NLI verification signals for comparing claims against official records."""

from __future__ import annotations

import re
from typing import Dict, List, Set, Tuple

import numpy as np

from .config import NLI_LABELS, NLI_MODEL_NAME

EDUCATION_TERMS: Dict[str, List[str]] = {
    "undergraduate": [
        "undergraduate",
        "undergrad",
        "bachelor",
        "b.tech",
        "btech",
        "graduation",
        "graduate",
    ],
    "postgraduate": [
        "postgraduate",
        "postgrad",
        "master",
        "m.tech",
        "mtech",
        "phd",
        "doctoral",
    ],
}

SCAM_BAIT_PATTERN = re.compile(
    r"\b(?:otp|missed call|whatsapp|before midnight|limited period offer|"
    r"forwards this message|share this message|shares this post|google form|"
    r"non government link|doubled in \d+ days|no marksheet needed|"
    r"no renewal ever needed|no documents required|fund closes this week|"
    r"clicking this link|click the link|clicks this link|on this link|"
    r"registration fee to confirm|enter bank details|bank passbook|"
    r"ration card number on this site|for lifetime just register)\b",
    flags=re.IGNORECASE,
)


def extract_numbers(text: str) -> Set[str]:
    """Normalize Indian-style digit separators ('1,10,000', '1 10 000' -> '110000') and extract digit tokens."""
    normalized = re.sub(r"(?<=\d)[,\s]+(?=\d)", "", str(text).lower())
    return set(re.findall(r"\d+", normalized))


def numeric_mismatch(query_text: str, retrieved_text: str) -> bool:
    """Return True if the claim contains any numeric token absent from the retrieved official text."""
    q_nums = extract_numbers(query_text)
    r_nums = extract_numbers(retrieved_text)
    if not q_nums:
        return False
    return len(q_nums - r_nums) > 0


def eligibility_mismatch(claim: str, reference: str) -> bool:
    """Check for disjoint education-level eligibility categories using strict word boundaries."""
    claim_lower = str(claim).lower()
    ref_lower = str(reference).lower()

    claim_cats = {
        label
        for label, terms in EDUCATION_TERMS.items()
        if any(re.search(rf"\b{re.escape(term)}\b", claim_lower) for term in terms)
    }
    ref_cats = {
        label
        for label, terms in EDUCATION_TERMS.items()
        if any(re.search(rf"\b{re.escape(term)}\b", ref_lower) for term in terms)
    }
    return bool(claim_cats and ref_cats and claim_cats.isdisjoint(ref_cats))


def extract_amounts(text: str) -> Set[float]:
    """Extract monetary amounts expressed with Rs, INR, ₹, or rupees."""
    normalized = re.sub(r"(?<=\d)[,\s]+(?=\d)", "", str(text).lower())
    pattern = (
        r"(?:\b(?:rs\.?(?!\w)|inr\b)|₹)\s*([\d]+(?:\.[\d]+)?)|"
        r"([\d]+(?:\.[\d]+)?)\s*\b(?:rupees|inr|rs\.?)\b"
    )
    amounts: Set[float] = set()
    for match in re.findall(pattern, normalized):
        raw_val = match[0] or match[1]
        try:
            amounts.add(float(raw_val))
        except ValueError:
            continue
    return amounts


def check_claim_mismatches(claim: str, reference: str) -> List[str]:
    """Run structured education-level, monetary-amount, and scam-bait checks."""
    claim_lower = str(claim).lower()
    ref_lower = str(reference).lower()
    mismatches: List[str] = []

    # 1. Education level
    claim_edu = {
        level
        for level, terms in EDUCATION_TERMS.items()
        if any(re.search(rf"\b{re.escape(term)}\b", claim_lower) for term in terms)
    }
    ref_edu = {
        level
        for level, terms in EDUCATION_TERMS.items()
        if any(re.search(rf"\b{re.escape(term)}\b", ref_lower) for term in terms)
    }
    if claim_edu and ref_edu and claim_edu.isdisjoint(ref_edu):
        mismatches.append(
            f"Education level mismatch: claim says {', '.join(sorted(claim_edu))}, "
            f"but reference says {', '.join(sorted(ref_edu))}."
        )

    # 2. Monetary amounts
    claim_amounts = extract_amounts(claim_lower)
    ref_amounts = extract_amounts(ref_lower)
    if claim_amounts and ref_amounts and claim_amounts.isdisjoint(ref_amounts):
        mismatches.append(
            f"Financial amount mismatch: claim states {sorted(claim_amounts)}, "
            f"but reference states {sorted(ref_amounts)}."
        )

    # 3. Scam / phishing bait patterns
    if SCAM_BAIT_PATTERN.search(claim_lower):
        mismatches.append("Suspicious phishing/scam solicitation pattern detected in claim.")

    return mismatches


class NLIVerifier:
    """Cross-encoder NLI wrapper scoring (retrieved_evidence, claim) pairs."""

    def __init__(self, model_name: str = NLI_MODEL_NAME) -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def predict(self, query_text: str, retrieved_text: str) -> Tuple[str, Dict[str, float]]:
        import torch

        scores = self.model.predict([(retrieved_text, query_text)])[0]
        probs = torch.softmax(torch.tensor(scores), dim=0).numpy()
        label = NLI_LABELS[int(np.argmax(probs))]
        scores_dict = {lbl: float(p) for lbl, p in zip(NLI_LABELS, probs)}
        return label, scores_dict
