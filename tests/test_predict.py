"""Unit tests for prediction utilities."""

from sentiment_api.config import LABELS
from sentiment_api.models.baseline import train_baseline
from sentiment_api.models.inference import SklearnSentimentModel


def test_sklearn_prediction_outputs() -> None:
    train_texts = [
        "i love this product",
        "this is awful",
        "it is fine",
        "absolutely fantastic",
        "not great at all",
        "it is okay",
    ]
    train_labels = [2, 0, 1, 2, 0, 1]

    model, _metrics = train_baseline(train_texts, train_labels, train_texts, train_labels)
    predictor = SklearnSentimentModel(model)

    predictions = predictor.predict(["i love it", "meh"])
    assert len(predictions) == 2
    assert predictions[0].label in LABELS
    assert 0.0 <= predictions[0].score <= 1.0
    assert set(predictions[0].scores.keys()) == set(LABELS)