"""Inference utilities for sentiment models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from joblib import load
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from sentiment_api.config import BEST_MODEL_FILE, LABELS
from sentiment_api.data import clean_text


@dataclass
class SentimentPrediction:
    """Prediction result for a single text input."""

    label: str
    score: float
    scores: Dict[str, float]


class SklearnSentimentModel:
    """Wrapper around a scikit-learn model for inference."""

    def __init__(self, model) -> None:
        self.model = model

    def predict(self, texts: List[str]) -> List[SentimentPrediction]:
        probabilities = self.model.predict_proba(texts)
        predictions = []
        for probs in probabilities:
            scores = {label: float(prob) for label, prob in zip(LABELS, probs)}
            best_label = max(scores, key=scores.get)
            predictions.append(
                SentimentPrediction(
                    label=best_label,
                    score=scores[best_label],
                    scores=scores,
                )
            )
        return predictions


class TransformerSentimentModel:
    """Wrapper around a transformer model for inference."""

    def __init__(self, model_dir: Path) -> None:
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        self.pipeline = pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            return_all_scores=True,
        )

    def predict(self, texts: List[str]) -> List[SentimentPrediction]:
        outputs = self.pipeline(texts)
        predictions = []
        for scores_list in outputs:
            scores = {item["label"].lower(): float(item["score"]) for item in scores_list}
            normalized = {label: scores.get(label, 0.0) for label in LABELS}
            best_label = max(normalized, key=normalized.get)
            predictions.append(
                SentimentPrediction(
                    label=best_label,
                    score=normalized[best_label],
                    scores=normalized,
                )
            )
        return predictions


def _load_metadata(best_model_path: Path) -> Dict[str, str]:
    if not best_model_path.exists():
        raise FileNotFoundError(
            f"Best model metadata not found at {best_model_path}. Run training first."
        )
    return json.loads(best_model_path.read_text())


def _clean_texts(texts: Iterable[str]) -> List[str]:
    return [clean_text(text) for text in texts]


def load_best_model(model_dir: Path = BEST_MODEL_FILE.parent):
    """Load the model defined in the best-model metadata file."""
    metadata = _load_metadata(model_dir / BEST_MODEL_FILE.name)
    model_type = metadata.get("type")
    model_path = Path(metadata.get("path", ""))
    if not model_path.is_absolute():
        model_path = (model_dir / model_path).resolve()
    if model_type == "sklearn":
        return SklearnSentimentModel(load(model_path)), metadata
    if model_type == "transformer":
        return TransformerSentimentModel(model_path), metadata
    raise ValueError(f"Unknown model type: {model_type}")


def predict(texts: Iterable[str], model_dir: Path = BEST_MODEL_FILE.parent) -> List[SentimentPrediction]:
    """Predict sentiment for a list of texts using the best model."""
    cleaned = _clean_texts(texts)
    model, _metadata = load_best_model(model_dir)
    return model.predict(cleaned)
