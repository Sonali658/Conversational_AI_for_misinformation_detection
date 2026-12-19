"""Train the 475,700-parameter character-level CustomLLM from scratch."""

import argparse
from scheme_verify.custom_llm import train_custom_llm
from scheme_verify.retriever import prepare_scheme_dataframe


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom decoder-only Transformer.")
    parser.add_argument("--data", default="data/final_dataset.csv", help="Path to scheme CSV.")
    parser.add_argument("--out", default="artifacts/custom_llm.pt", help="Output checkpoint path.")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate.")
    args = parser.parse_args()

    df = prepare_scheme_dataframe(args.data)
    model, tokenizer, losses = train_custom_llm(
        df=df,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        checkpoint_path=args.out,
    )
    print(f"Trained CustomLLM ({model.count_parameters():,} params, V={tokenizer.vocab_size})")
    print(f"Initial Loss: {losses[0]:.4f} -> Final Loss: {losses[-1]:.4f}")
    print(f"Checkpoint saved to {args.out}")


if __name__ == "__main__":
    main()
