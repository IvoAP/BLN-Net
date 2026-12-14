import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class SyntheticExperimentRow:
    dataset: str
    num_classes: int
    regime: str
    generator: str
    B: float
    eps: float
    latent_dim: int
    model: str
    balanced_accuracy: float
    f1_macro: float
    recall_macro: float
    precision_macro: float
    mia_auc: float
    tpr_at_1pct_fpr: float
    mia_advantage: float
    dcr_train_median: float
    dcr_holdout_median: float
    dcr_ratio: float
    mean_wasserstein: float
    synthetic_samples: int
    test_samples: int
    train_time_s: float

    def to_dict(self) -> dict[str, str | int | float]:
        return asdict(self)


def save_synthetic_report(
    rows: list[SyntheticExperimentRow],
    output_dir: str | Path,
    *,
    dataset: str,
    num_classes: int,
) -> tuple[Path, Path]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    dicts = [r.to_dict() for r in rows]
    run_df = pd.DataFrame(dicts)

    run_csv = out_path / f"synthetic_bln_{dataset}_{num_classes}c.csv"
    run_json = out_path / f"synthetic_bln_{dataset}_{num_classes}c.json"
    summary_csv = out_path / "synthetic_summary.csv"

    _upsert_csv(run_csv, run_df)
    _upsert_csv(summary_csv, run_df)

    existing_rows: list[dict[str, object]] = []
    if run_json.is_file():
        existing_rows = json.loads(run_json.read_text(encoding="utf-8"))

    by_key = {(r["dataset"], r["num_classes"], r["generator"], r["model"]): r for r in existing_rows}
    for row in dicts:
        by_key[(row["dataset"], row["num_classes"], row["generator"], row["model"])] = row
    run_json.write_text(json.dumps(list(by_key.values()), indent=2, ensure_ascii=False), encoding="utf-8")

    return run_csv, run_json


def _upsert_csv(csv_path: Path, new_df: pd.DataFrame) -> None:
    if csv_path.is_file():
        existing_df = pd.read_csv(csv_path)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["dataset", "num_classes", "generator", "model"],
            keep="last",
        )
    else:
        combined = new_df

    combined = combined.sort_values(
        ["dataset", "num_classes", "generator", "f1_macro"],
        ascending=[True, True, True, False],
    )
    combined.to_csv(csv_path, index=False, encoding="utf-8")
