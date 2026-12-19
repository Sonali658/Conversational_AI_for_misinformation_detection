"""Tamper-robustness evaluation suite for Conversational AI for Misinformation Detection."""

from __future__ import annotations

import random
import re
from typing import Optional

import pandas as pd

from .signals import numeric_mismatch


def tamper_numbers(text: str) -> Optional[str]:
    """Replace one numeric token with an offset value guaranteed to trigger a numeric mismatch."""
    numbers = re.findall(r"\d+", str(text))
    if not numbers:
        return None
    target = random.choice(numbers)
    for step in range(1, 10):
        new_value = str(int(target) + step * (10 ** (len(target) - 1)))
        tampered = str(text).replace(target, new_value, 1)
        if numeric_mismatch(tampered, text):
            return tampered
    return str(text).replace(target, str(int(target) + 999), 1)


def build_eval_set(
    df: pd.DataFrame,
    n_genuine: int = 40,
    n_fake: int = 40,
    seed: int = 42,
) -> pd.DataFrame:
    """Build reproducible tamper-robustness evaluation split from genuine records."""
    random.seed(seed)
    genuine_pool = df[df["Label"] == "Genuine"]

    genuine_rows = genuine_pool.sample(n=min(n_genuine, len(genuine_pool)), random_state=seed)
    eval_rows = [{"query": row["text"], "true_label": "Genuine"} for _, row in genuine_rows.iterrows()]

    tamper_candidates = genuine_pool.sample(n=min(n_fake, len(genuine_pool)), random_state=seed + 1)
    for _, row in tamper_candidates.iterrows():
        tampered = tamper_numbers(row["text"])
        if tampered:
            eval_rows.append({"query": tampered, "true_label": "Fake"})

    return pd.DataFrame(eval_rows)
