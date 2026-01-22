"""Data loading and preprocessing utilities."""

from __future__ import annotations

import re
from typing import Iterable, Optional

from datasets import Dataset, DatasetDict, load_dataset

TEXT_COLUMNS = ["text", "sentence", "content", "review"]


_CLEAN_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"http\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")


def clean_text(text: str) -> str:
    """Normalize and clean a single text sample."""
    if not isinstance(text, str):
        return ""
    cleaned = text.lower()
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _MENTION_RE.sub("", cleaned)
    cleaned = cleaned.replace("#", "")
    cleaned = _CLEAN_RE.sub(" ", cleaned).strip()
    return cleaned


def _detect_text_column(columns: Iterable[str]) -> str:
    for column in TEXT_COLUMNS:
        if column in columns:
            return column
    raise ValueError(f"No known text column found. Columns: {sorted(columns)}")


def load_tweet_eval(sample_size: Optional[int] = None, seed: int = 42) -> DatasetDict:
    """Load the TweetEval sentiment dataset and apply cleaning.

    Args:
        sample_size: Optional number of samples per split to keep.
        seed: Random seed used when shuffling before subsampling.
    """
    dataset = load_dataset("tweet_eval", "sentiment")
    text_column = _detect_text_column(dataset["train"].column_names)

    def _clean(batch: dict) -> dict:
        batch["text"] = [clean_text(text) for text in batch[text_column]]
        return batch

    cleaned = DatasetDict()
    for split, split_data in dataset.items():
        split_data = split_data.map(_clean, batched=True)
        if text_column != "text":
            split_data = split_data.remove_columns([text_column])
        if sample_size is not None:
            split_data = split_data.shuffle(seed=seed).select(
                range(min(sample_size, len(split_data)))
            )
        cleaned[split] = split_data
    return cleaned


def to_texts_labels(dataset: Dataset) -> tuple[list[str], list[int]]:
    """Extract texts and labels from a Dataset split."""
    return dataset["text"], dataset["label"]