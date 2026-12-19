"""Build and persist the FAISS IndexFlatL2 vector store from a scheme CSV."""

import argparse
from scheme_verify.retriever import SchemeRetriever, prepare_scheme_dataframe


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS index for Conversational AI for Misinformation Detection.")
    parser.add_argument("--data", default="data/final_dataset.csv", help="Path to scheme CSV.")
    parser.add_argument("--out", default="artifacts/scheme_index.faiss", help="Output FAISS index path.")
    args = parser.parse_args()

    df = prepare_scheme_dataframe(args.data)
    retriever = SchemeRetriever(df)
    retriever.save_index(args.out)
    print(f"Saved FAISS index with {retriever.index.ntotal} vectors to {args.out}")


if __name__ == "__main__":
    main()
