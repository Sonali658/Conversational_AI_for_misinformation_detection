"""End-to-end RAG + NLI + Ordered 7-Rule Verification Pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

from .config import HIGH_CONFIDENCE_DISTANCE, MAX_ACCEPTABLE_DISTANCE
from .signals import (
    check_claim_mismatches,
    eligibility_mismatch,
    numeric_mismatch,
)

if TYPE_CHECKING:
    from .custom_llm import GuardedExplainer
    from .retriever import SchemeRetriever
    from .signals import NLIVerifier


def evaluate_decision_cascade(
    best_distance: float,
    matched_label: str,
    matched_scheme: str,
    has_numeric_mismatch: bool,
    attribute_mismatches: list[str],
    has_eligibility_error: bool,
    nli_label: str,
) -> tuple[str, str, str]:
    """Apply priority rules R1-R7 and return (verdict, rule_id, primary_reason)."""
    if best_distance > MAX_ACCEPTABLE_DISTANCE:
        return (
            "Fake",
            "R1",
            "No closely matching official scheme was found in the verified knowledge base.",
        )
    if matched_label.lower() == "fake":
        return (
            "Fake",
            "R2",
            f"The claim matches a known fake scheme in the dataset ('{matched_scheme}').",
        )
    if has_numeric_mismatch:
        return (
            "Fake",
            "R3",
            "Numerical mismatch detected between the claim and the retrieved scheme information.",
        )
    if attribute_mismatches or has_eligibility_error:
        reason = (
            " ".join(attribute_mismatches)
            if attribute_mismatches
            else "Eligibility mismatch detected between the claim and scheme."
        )
        return ("Fake", "R4", reason)
    if nli_label == "contradiction":
        return (
            "Fake",
            "R5",
            "The claim contradicts the retrieved scheme information.",
        )
    if nli_label == "entailment" or (
        matched_label.lower() == "genuine" and best_distance < HIGH_CONFIDENCE_DISTANCE
    ):
        return (
            "Genuine",
            "R6",
            "The retrieved information supports the claim, and no checked attribute mismatch was detected.",
        )
    return (
        "Fake",
        "R7",
        "The available evidence does not establish the claim as genuine. "
        "It is classified as Fake under the system's binary-decision policy, "
        "as entailment has not been established.",
    )


class SchemeVerificationPipeline:
    """Full evidence-grounded verification pipeline."""

    def __init__(
        self,
        retriever: "SchemeRetriever",
        nli_verifier: "NLIVerifier",
        explainer: Optional["GuardedExplainer"] = None,
    ) -> None:
        from .custom_llm import GuardedExplainer

        self.retriever = retriever
        self.nli_verifier = nli_verifier
        self.explainer = explainer or GuardedExplainer()

    def verify(self, query_text: str, k: int = 3) -> Dict[str, Any]:
        retrieved_df, distances = self.retriever.retrieve_top_k(query_text, k=k)
        if retrieved_df.empty:
            return {
                "query": query_text,
                "matched_scheme": None,
                "retrieved_text": "",
                "distance": None,
                "numeric_mismatch": False,
                "nli_label": "neutral",
                "nli_scores": {},
                "rule_fired": "R0",
                "verdict": "Unverified",
                "primary_reason": "No scheme records were retrieved.",
                "llm_explanation": self.explainer.explain(query_text, "Unverified"),
            }

        best_match = retrieved_df.iloc[0]
        best_distance = float(distances[0])
        retrieved_text = str(best_match["text"])
        matched_label = str(best_match["Label"]).strip()
        matched_scheme = str(best_match["scheme_name"])

        num_mis = numeric_mismatch(query_text, retrieved_text)
        elig_err = eligibility_mismatch(query_text, retrieved_text)
        attr_mismatches = check_claim_mismatches(query_text, retrieved_text)
        nli_label, nli_scores = self.nli_verifier.predict(query_text, retrieved_text)

        verdict, rule_id, primary_reason = evaluate_decision_cascade(
            best_distance=best_distance,
            matched_label=matched_label,
            matched_scheme=matched_scheme,
            has_numeric_mismatch=num_mis,
            attribute_mismatches=attr_mismatches,
            has_eligibility_error=elig_err,
            nli_label=nli_label,
        )

        explanation = self.explainer.explain(query_text, verdict)

        return {
            "query": query_text,
            "matched_scheme": matched_scheme,
            "retrieved_text": retrieved_text,
            "distance": best_distance,
            "numeric_mismatch": num_mis,
            "attribute_mismatches": attr_mismatches,
            "nli_label": nli_label,
            "nli_scores": nli_scores,
            "rule_fired": rule_id,
            "verdict": verdict,
            "primary_reason": primary_reason,
            "llm_explanation": explanation,
        }
