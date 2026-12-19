"""CLI interface to verify Indian government scheme claims."""

import argparse
import json
from pathlib import Path

from scheme_verify.custom_llm import GuardedExplainer
from scheme_verify.pipeline import SchemeVerificationPipeline
from scheme_verify.retriever import SchemeRetriever, prepare_scheme_dataframe
from scheme_verify.signals import NLIVerifier


def build_pipeline(data_path: str, index_path: str | None, llm_ckpt: str | None) -> SchemeVerificationPipeline:
    df = prepare_scheme_dataframe(data_path)
    retriever = SchemeRetriever(df, index_path=index_path)
    nli = NLIVerifier()
    explainer = GuardedExplainer.from_checkpoint(llm_ckpt) if llm_ckpt and Path(llm_ckpt).exists() else GuardedExplainer()
    return SchemeVerificationPipeline(retriever=retriever, nli_verifier=nli, explainer=explainer)


def main() -> None:
    parser = argparse.ArgumentParser(description="Conversational AI for Misinformation Detection CLI Verifier")
    parser.add_argument("--claim", type=str, help="Single claim text to verify.")
    parser.add_argument("--interactive", action="store_true", help="Run interactive verification REPL.")
    parser.add_argument("--data", default="data/sample_schemes.csv", help="Path to scheme CSV.")
    parser.add_argument("--index", default=None, help="Optional pre-built FAISS index path.")
    parser.add_argument("--llm", default=None, help="Optional trained custom_llm.pt checkpoint.")
    parser.add_argument("--json", action="store_true", help="Print full structured JSON output.")
    args = parser.parse_args()

    pipeline = build_pipeline(args.data, args.index, args.llm)

    if args.claim:
        res = pipeline.verify(args.claim)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"\nVERDICT : {res['verdict']} (Rule {res['rule_fired']})")
            print(f"MATCHED : {res['matched_scheme']} (L2={res['distance']:.3f})")
            print(f"NLI     : {res['nli_label']} {res['nli_scores']}")
            print(f"REASON  : {res['primary_reason']}")
            print(f"EXPLAIN : {res['llm_explanation']}\n")
        return

    if args.interactive:
        print("Conversational AI for Misinformation Detection Interactive Verifier (type 'quit' to exit)")
        while True:
            claim = input("\nEnter claim > ").strip()
            if not claim or claim.lower() in {"quit", "exit"}:
                break
            res = pipeline.verify(claim)
            print(f"  Verdict : {res['verdict']} (Rule {res['rule_fired']})")
            print(f"  Matched : {res['matched_scheme']}")
            print(f"  Reason  : {res['primary_reason']}")
            print(f"  Explain : {res['llm_explanation']}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
