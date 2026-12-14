import json
from pathlib import Path

import pandas as pd

from .evaluator import ParetoExperimentRow


def save_pareto_report(
    rows: list[ParetoExperimentRow],
    output_dir: str | Path,
    *,
    dataset: str,
    num_classes: int,
) -> tuple[Path, Path]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    dicts = [r.to_dict() for r in rows]
    run_df = pd.DataFrame(dicts)

    run_csv = out_path / f"pareto_{dataset}_{num_classes}c.csv"
    run_json = out_path / f"pareto_{dataset}_{num_classes}c.json"
    summary_csv = out_path / "pareto_summary.csv"

    _upsert_csv(run_csv, run_df)
    _upsert_csv(summary_csv, run_df)

    existing_rows: list[dict[str, object]] = []
    if run_json.is_file():
        existing_rows = json.loads(run_json.read_text(encoding="utf-8"))

    by_key = {_row_key(r): r for r in existing_rows}
    for row in dicts:
        by_key[_row_key(row)] = row
    run_json.write_text(json.dumps(list(by_key.values()), indent=2, ensure_ascii=False), encoding="utf-8")

    return run_csv, run_json


def _row_key(row: dict[str, object]) -> tuple[object, ...]:
    b_val = row.get("B")
    b_key = None if b_val is None or pd.isna(b_val) else float(b_val)
    return (row.get("dataset"), row.get("num_classes"), row.get("regime"), b_key, row.get("model"))


def _upsert_csv(csv_path: Path, new_df: pd.DataFrame) -> None:
    if csv_path.is_file():
        existing_df = pd.read_csv(csv_path)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined = new_df

    combined["_B_key"] = combined["B"].fillna(-1.0)
    combined = combined.drop_duplicates(
        subset=["dataset", "num_classes", "regime", "_B_key", "model"],
        keep="last",
    )
    combined = combined.sort_values(
        ["dataset", "num_classes", "regime", "_B_key", "f1_macro"],
        ascending=[True, True, True, True, False],
    ).drop(columns=["_B_key"])
    combined.to_csv(csv_path, index=False, encoding="utf-8")
