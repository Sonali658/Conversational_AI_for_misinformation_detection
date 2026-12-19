"""Reproduce the tamper-robustness evaluation benchmark."""

import argparse
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from scheme_verify.evaluation import build_eval_set
from scheme_verify.pipeline import SchemeVerificationPipeline
from scheme_verify.retriever import SchemeRetriever, prepare_scheme_dataframe
from scheme_verify.signals import NLIVerifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tamper-robustness evaluation.")
    parser.add_argument("--data", default="data/final_dataset.csv", help="Path to dataset CSV.")
    parser.add_argument("--n-genuine", type=int, default=40)
    parser.add_argument("--n-fake", type=int, default=40)
    args = parser.parse_args()

    df = prepare_scheme_dataframe(args.data)
    eval_df = build_eval_set(df, n_genuine=args.n_genuine, n_fake=args.n_fake)

    pipeline = SchemeVerificationPipeline(
        retriever=SchemeRetriever(df),
        nli_verifier=NLIVerifier(),
    )

    preds = []
    for _, row in eval_df.iterrows():
        verdict = pipeline.verify(row["query"])["verdict"]
        preds.append("Fake" if verdict == "Unverified" else verdict)

    eval_df["predicted_label"] = preds
    print(f"Evaluated {len(eval_df)} claims | Accuracy: {accuracy_score(eval_df['true_label'], eval_df['predicted_label']):.4f}")
    print(classification_report(eval_df["true_label"], eval_df["predicted_label"], zero_division=0))
    print("Confusion Matrix [Genuine, Fake]:")
    print(confusion_matrix(eval_df["true_label"], eval_df["predicted_label"], labels=["Genuine", "Fake"]))


if __name__ == "__main__":
    main()
