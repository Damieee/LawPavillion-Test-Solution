# Sentiment Analysis API

FastAPI service that classifies text as positive, negative, or neutral. It includes a baseline TF-IDF + Logistic Regression model and a transformer (DistilBERT) fine-tuned on TweetEval.

## Setup

Recommended Python: 3.10 or 3.11 (PyTorch support is best on these versions).

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train models

```bash
python scripts/train.py --sample-size 5000 --epochs 2
```

Artifacts:
- Best model metadata: `models/best_model.json`
- Metrics summary: `models/metrics.json`
- Baseline model: `models/baseline.joblib`
- Transformer model: `models/transformer/`

To skip transformer training:

```bash
python scripts/train.py --skip-transformer
```

## Run the API (local)

```bash
uvicorn sentiment_api.api:app --host 0.0.0.0 --port 8000 --app-dir src
```

Example requests:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"text": "I love it"}'
```

```bash
curl -X POST http://localhost:8000/predict/batch -H "Content-Type: application/json" -d '{"texts": ["Great work", "Meh", "Terrible"]}'
```

```bash
curl http://localhost:8000/health
```

## Run with Docker

```bash
docker compose up --build
```

Make sure `models/best_model.json` and the referenced model artifacts exist locally before starting the container, or run training first and keep the `models/` volume mounted.

## Tests

```bash
pytest
```

## Model choices and evaluation

- Baseline: TF-IDF + Logistic Regression for fast, interpretable performance.
- Transformer: DistilBERT fine-tuned for higher accuracy on nuanced sentiment.

Both models are evaluated with accuracy, macro F1, and confusion matrix. The training script writes metrics into `models/metrics.json` and selects the best-performing model based on validation macro F1.
