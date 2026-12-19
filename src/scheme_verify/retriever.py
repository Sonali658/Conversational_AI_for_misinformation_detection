"""Dense semantic retriever using all-MiniLM-L6-v2 and FAISS IndexFlatL2."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from .config import EMBEDDING_MODEL_NAME


def prepare_scheme_dataframe(csv_path: str | Path) -> pd.DataFrame:
    """Load a scheme CSV and construct the unified 'text' field."""
    df = pd.read_csv(csv_path)
    if "text" not in df.columns:
        df["text"] = (
            df["scheme_name"].fillna("").astype(str)
            + ". "
            + df["title"].fillna("").astype(str)
            + ". "
            + df["description"].fillna("").astype(str)
        )
    return df


class SchemeRetriever:
    """Exact dense vector retriever over the government-scheme knowledge base."""

    def __init__(
        self,
        df: pd.DataFrame,
        model_name: str = EMBEDDING_MODEL_NAME,
        index_path: Optional[str | Path] = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.model = SentenceTransformer(model_name)
        if index_path and Path(index_path).exists():
            self.index = faiss.read_index(str(index_path))
        else:
            self.index = self._build_index()

    def _build_index(self) -> faiss.IndexFlatL2:
        embeddings = self.model.encode(
            self.df["text"].tolist(),
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings)
        return index

    def save_index(self, out_path: str | Path) -> None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out_path))

    def retrieve_top_k(self, query: str, k: int = 3) -> Tuple[pd.DataFrame, np.ndarray]:
        q_emb = self.model.encode([query], convert_to_numpy=True).astype(np.float32)
        k_eff = min(k, self.index.ntotal)
        distances, indices = self.index.search(q_emb, k_eff)
        valid = indices[0] >= 0
        retrieved_df = self.df.iloc[indices[0][valid]].copy()
        return retrieved_df, distances[0][valid]
