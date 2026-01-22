"""FastAPI application for sentiment inference."""

from __future__ import annotations

from typing import Dict, List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, validator

from sentiment_api.data import clean_text
from sentiment_api.models.inference import SentimentPrediction, load_best_model

app = FastAPI(title="Sentiment Analysis API", version="0.1.0")


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)

    @validator("text")
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text cannot be blank")
        return value


class BatchPredictRequest(BaseModel):
    texts: List[str] = Field(..., min_items=1)

    @validator("texts", each_item=True)
    def texts_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("texts cannot contain blank values")
        return value


class PredictResponse(BaseModel):
    label: str
    score: float
    scores: Dict[str, float]


class BatchPredictResponse(BaseModel):
    predictions: List[PredictResponse]


@app.on_event("startup")
def _load_model() -> None:
    try:
        model, metadata = load_best_model()
    except FileNotFoundError:
        model, metadata = None, {"type": "missing"}
    app.state.model = model
    app.state.metadata = metadata


def _ensure_model():
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the model first.")
    return model


def _to_response(prediction: SentimentPrediction) -> PredictResponse:
    return PredictResponse(
        label=prediction.label,
        score=prediction.score,
        scores=prediction.scores,
    )


@app.get("/health")
def health_check() -> Dict[str, str]:
    metadata = getattr(app.state, "metadata", {"type": "unknown"})
    return {"status": "ok", "model_type": metadata.get("type", "unknown")}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    model = _ensure_model()
    cleaned = clean_text(request.text)
    prediction = model.predict([cleaned])[0]
    return _to_response(prediction)


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    model = _ensure_model()
    cleaned = [clean_text(text) for text in request.texts]
    predictions = model.predict(cleaned)
    return BatchPredictResponse(predictions=[_to_response(p) for p in predictions])
