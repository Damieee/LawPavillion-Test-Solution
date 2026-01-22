"""Baseline TF-IDF + Logistic Regression model."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sentiment_api.metrics import compute_metrics


def train_baseline(
    train_texts: List[str],
    train_labels: List[int],
    eval_texts: List[str],
    eval_labels: List[int],
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Train and evaluate a TF-IDF + Logistic Regression pipeline."""
    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=50000,
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=0.95,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    n_jobs=1,
                    class_weight="balanced",
                    multi_class="auto",
                ),
            ),
        ]
    )
    model.fit(train_texts, train_labels)
    preds = model.predict(eval_texts)
    metrics = compute_metrics(eval_labels, preds.tolist())
    return model, metrics


def save_baseline(model: Pipeline, output_path: str) -> None:
    """Persist the baseline model to disk."""
    dump(model, output_path)
