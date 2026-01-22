"""Train baseline and transformer sentiment models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sentiment_api.config import BEST_MODEL_FILE, LABELS, METRICS_FILE
from sentiment_api.data import load_tweet_eval, to_texts_labels
from sentiment_api.metrics import compute_metrics
from sentiment_api.models.baseline import save_baseline, train_baseline
from sentiment_api.models.transformer import train_transformer


def _evaluate_baseline(model, dataset_split) -> Dict[str, Any]:
    texts, labels = to_texts_labels(dataset_split)
    preds = model.predict(texts)
    return compute_metrics(labels, preds.tolist())


def _relative_path(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train sentiment analysis models.")
    parser.add_argument("--sample-size", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--skip-transformer", action="store_true")
    parser.add_argument("--model-dir", type=str, default="models")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_tweet_eval(sample_size=args.sample_size, seed=args.seed)
    train_texts, train_labels = to_texts_labels(dataset["train"])
    val_texts, val_labels = to_texts_labels(dataset["validation"])

    baseline_model, baseline_val_metrics = train_baseline(
        train_texts,
        train_labels,
        val_texts,
        val_labels,
    )
    baseline_path = model_dir / "baseline.joblib"
    save_baseline(baseline_model, str(baseline_path))
    baseline_test_metrics = _evaluate_baseline(baseline_model, dataset["test"])

    results: Dict[str, Any] = {
        "baseline": {
            "validation": baseline_val_metrics,
            "test": baseline_test_metrics,
        }
    }

    best_type = "sklearn"
    best_path = baseline_path
    best_score = baseline_val_metrics["f1_macro"]

    if not args.skip_transformer:
        transformer_dir, transformer_metrics = train_transformer(
            dataset["train"],
            dataset["validation"],
            output_dir=model_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        results["transformer"] = {
            "validation": transformer_metrics,
        }

        transformer_score = transformer_metrics.get("eval_f1_macro")
        if transformer_score is None:
            transformer_score = transformer_metrics.get("f1_macro", 0.0)
        if float(transformer_score) > best_score:
            best_type = "transformer"
            best_path = transformer_dir
            best_score = float(transformer_score)

    best_path_value = _relative_path(best_path, model_dir)
    metrics_payload = {
        "labels": LABELS,
        "results": results,
        "best": {
            "type": best_type,
            "path": best_path_value,
            "f1_macro": best_score,
        },
    }
    METRICS_FILE.write_text(json.dumps(metrics_payload, indent=2))
    BEST_MODEL_FILE.write_text(
        json.dumps(
            {
                "type": best_type,
                "path": best_path_value,
                "f1_macro": best_score,
            },
            indent=2,
        )
    )

    print(f"Best model: {best_type} ({best_path})")


if __name__ == "__main__":
    main()
