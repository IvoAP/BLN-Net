import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score


@dataclass(frozen=True)
class EvaluationResult:
    dataset: str
    num_classes: int
    model: str
    balanced_accuracy: float
    f1_macro: float
    recall_macro: float
    precision_macro: float
    train_samples: int
    test_samples: int
    train_time_s: float
    predict_time_s: float

    def to_dict(self) -> dict[str, str | int | float]:
        return asdict(self)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    dataset: str,
    num_classes: int,
    model: str,
    train_samples: int,
    test_samples: int,
    train_time_s: float,
    predict_time_s: float,
) -> EvaluationResult:
    return EvaluationResult(
        dataset=dataset,
        num_classes=num_classes,
        model=model,
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        f1_macro=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        recall_macro=float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        precision_macro=float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        train_samples=int(train_samples),
        test_samples=int(test_samples),
        train_time_s=round(float(train_time_s), 3),
        predict_time_s=round(float(predict_time_s), 3),
    )


def save_metrics_report(
    results: list[EvaluationResult],
    output_dir: str | Path,
    dataset: str,
    num_classes: int,
) -> tuple[Path, Path]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rows = [r.to_dict() for r in results]
    run_df = pd.DataFrame(rows)

    run_csv = out_path / f"metrics_{dataset}_{num_classes}c.csv"
    run_json = out_path / f"metrics_{dataset}_{num_classes}c.json"
    summary_csv = out_path / "metrics_summary.csv"

    _upsert_metrics_csv(run_csv, run_df)
    _upsert_metrics_csv(summary_csv, run_df)

    existing_rows: list[dict[str, object]] = []
    if run_json.is_file():
        existing_rows = json.loads(run_json.read_text(encoding="utf-8"))
    by_key = {(r["dataset"], r["num_classes"], r["model"]): r for r in existing_rows}
    for row in rows:
        by_key[(row["dataset"], row["num_classes"], row["model"])] = row
    run_json.write_text(json.dumps(list(by_key.values()), indent=2, ensure_ascii=False), encoding="utf-8")

    return run_csv, run_json


def _upsert_metrics_csv(csv_path: Path, new_df: pd.DataFrame) -> None:
    if csv_path.is_file():
        existing_df = pd.read_csv(csv_path)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["dataset", "num_classes", "model"], keep="last")
    else:
        combined = new_df
    combined = combined.sort_values(["dataset", "num_classes", "f1_macro"], ascending=[True, True, False])
    combined.to_csv(csv_path, index=False, encoding="utf-8")
