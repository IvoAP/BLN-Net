import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DEFAULT_INPUT = Path(__file__).resolve().parent / "results" / "bln_mia" / "pareto_summary.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "bln_mia" / "plots"

MODEL_ORDER = ["BLN_Encoder", "RF", "DT", "DNN", "MLP", "KNN", "SVC", "RL"]


def _ordered_models(models: list[str]) -> list[str]:
    known = [m for m in MODEL_ORDER if m in models]
    extras = sorted(m for m in models if m not in MODEL_ORDER)
    return known + extras


def _select_plot_rows(df: pd.DataFrame) -> pd.DataFrame:
    regimes = set(df["regime"].unique())
    if "synthetic_bln_gmm" in regimes:
        return df[df["regime"].isin(["synthetic_bln_gmm", "bln_auto"])]
    if "bln_auto" in regimes:
        return df[df["regime"] == "bln_auto"]
    return df


def plot_scenario_bars(
    df_sub: pd.DataFrame,
    num_classes: int,
    out_dir: Path,
    show: bool,
    filename_suffix: str = "",
) -> Path:
    auto_df = _select_plot_rows(df_sub)

    models = _ordered_models(auto_df["model"].unique().tolist())
    ordered_df = auto_df.set_index("model").loc[models].reset_index()

    fig, ax = plt.subplots(figsize=(10.5, 6.0), dpi=140)
    colors = ["#1f2937" if m == "BLN_Encoder" else "#2563eb" for m in ordered_df["model"]]

    bars = ax.bar(ordered_df["model"], ordered_df["mia_auc"], color=colors, width=0.62, edgecolor="#111827", alpha=0.9)
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1.8, label="Random Guess (AUC = 0.50)")

    for bar, val in zip(bars, ordered_df["mia_auc"], strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.010,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=11.5,
            fontweight="bold",
        )

    ax.set_ylim(0.0, max(0.72, float(ordered_df["mia_auc"].max()) + 0.10))
    ax.set_title(f"MIA AUC per Model ({num_classes} classes)", fontsize=16, fontweight="bold", pad=12)
    ax.set_xlabel("Model (Encoder & Downstream Classifiers)", fontsize=13.5, labelpad=8)
    ax.set_ylabel("MIA AUC (closer to 0.50 = stronger privacy)", fontsize=13.5, labelpad=8)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=12)

    fig.tight_layout()
    out_path = out_dir / f"mia_auc_bars{filename_suffix}_{num_classes}c.png"
    fig.savefig(out_path, bbox_inches="tight")
    if not show:
        plt.close(fig)
    return out_path


def plot_all_scenarios_overview(
    df_ds: pd.DataFrame,
    out_dir: Path,
    show: bool,
    filename_suffix: str = "",
) -> Path | None:
    auto_df = _select_plot_rows(df_ds)

    classes_present = [c for c in (2, 6, 15) if c in set(auto_df["num_classes"].unique())]
    if len(classes_present) <= 1:
        return None

    models = _ordered_models(auto_df["model"].unique().tolist())
    x = list(range(len(models)))
    width = 0.27
    palette = {2: "#2563eb", 6: "#059669", 15: "#d97706"}

    fig, ax = plt.subplots(figsize=(13.2, 6.4), dpi=140)
    offsets = {
        cls_val: (i - (len(classes_present) - 1) / 2.0) * width
        for i, cls_val in enumerate(classes_present)
    }

    for num_cls in classes_present:
        sub = auto_df[auto_df["num_classes"] == num_cls].set_index("model")
        vals = [float(sub.loc[m, "mia_auc"]) if m in sub.index else 0.0 for m in models]
        pos = [xi + offsets[num_cls] for xi in x]
        bars = ax.bar(
            pos,
            vals,
            width=width,
            label=f"{num_cls} classes",
            color=palette.get(num_cls, "#6b7280"),
            edgecolor="#111827",
            alpha=0.9,
        )
        for bar, val in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.008,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    ax.axhline(0.5, color="red", linestyle="--", linewidth=1.8, label="Random Guess (AUC = 0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_ylim(0.0, max(0.72, float(auto_df["mia_auc"].max()) + 0.12))
    ax.set_title("MIA AUC by Model Across Scenarios (2, 6, 15 classes)", fontsize=16, fontweight="bold", pad=12)
    ax.set_xlabel("Model (Encoder & Downstream Classifiers)", fontsize=13.5, labelpad=8)
    ax.set_ylabel("MIA AUC (closer to 0.50 = stronger privacy)", fontsize=13.5, labelpad=8)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=11.5, ncol=2)

    fig.tight_layout()
    out_path = out_dir / f"mia_auc_bars_overview{filename_suffix}.png"
    fig.savefig(out_path, bbox_inches="tight")
    if not show:
        plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MIA AUC bar plots for 2, 6, and 15 classes.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to pareto_summary.csv.")
    parser.add_argument("--dataset", choices=["ml", "dnn"], help="Filter by dataset.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for PNGs.")
    parser.add_argument("--show", action="store_true", help="Display plots interactively after saving.")
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Results file not found: {args.input}")

    df = pd.read_csv(args.input)
    if args.dataset:
        df = df[df["dataset"] == args.dataset]

    if df.empty:
        raise ValueError("No rows found to plot.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    datasets = sorted(df["dataset"].unique())
    multi_ds = len(datasets) > 1

    for ds_name in datasets:
        df_ds = df[df["dataset"] == ds_name]
        suffix = f"_{ds_name}" if multi_ds else ""
        present = sorted(int(c) for c in df_ds["num_classes"].unique())
        missing = [c for c in (2, 6, 15) if c not in present]
        if missing:
            print(f"[Info] Scenarios not yet in CSV: {missing}")

        for num_cls in present:
            df_sub = df_ds[df_ds["num_classes"] == num_cls]
            out_file = plot_scenario_bars(df_sub, num_cls, args.output_dir, show=args.show, filename_suffix=suffix)
            generated.append(out_file)

        overview = plot_all_scenarios_overview(df_ds, args.output_dir, show=args.show, filename_suffix=suffix)
        if overview is not None:
            generated.append(overview)

    print("Saved plots:")
    for path in generated:
        print(f"  - {path}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
