"""Transformer model training utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from sentiment_api.config import LABELS
from sentiment_api.metrics import compute_metrics_from_logits


def train_transformer(
    train_dataset,
    eval_dataset,
    output_dir: Path,
    model_name: str = "distilbert-base-uncased",
    epochs: int = 2,
    batch_size: int = 16,
    seed: int = 42,
) -> Tuple[Path, Dict[str, Any]]:
    """Fine-tune a transformer model for sentiment classification."""
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize(batch: dict) -> dict:
        return tokenizer(
            batch["text"],
            truncation=True,
            padding=False,
            max_length=128,
        )

    tokenized_train = train_dataset.map(tokenize, batched=True)
    tokenized_eval = eval_dataset.map(tokenize, batched=True)

    keep_columns = set(tokenizer.model_input_names) | {"label"}
    tokenized_train = tokenized_train.remove_columns(
        [col for col in tokenized_train.column_names if col not in keep_columns]
    )
    tokenized_eval = tokenized_eval.remove_columns(
        [col for col in tokenized_eval.column_names if col not in keep_columns]
    )

    tokenized_train.set_format(type="torch")
    tokenized_eval.set_format(type="torch")

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label={i: label for i, label in enumerate(LABELS)},
        label2id={label: i for i, label in enumerate(LABELS)},
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        seed=seed,
        logging_steps=50,
        save_total_limit=2,
        report_to=[],
    )

    def _compute_metrics(eval_pred):
        logits, labels = eval_pred
        return compute_metrics_from_logits(np.asarray(logits), np.asarray(labels))

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=_compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()

    save_path = output_dir / "transformer"
    save_path.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(save_path))
    tokenizer.save_pretrained(str(save_path))

    return save_path, metrics
