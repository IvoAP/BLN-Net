import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bln import BLNTrainConfig, encode_latents, train_bln_encoder
from lod_data import apply_class_profile, clean_dataset, load_ml_dataset
from mia import prepare_bln_split
from synthetic import ConditionalGMMGenerator
from training import BalanceConfig, FeatureSelectionConfig

DEFAULT_CSV = Path(__file__).resolve().parent / "results" / "synthetic_bln" / "wasserstein_per_class.csv"
DEFAULT_PLOT = Path(__file__).resolve().parent / "results" / "synthetic_bln" / "plots" / "wasserstein_bars_overview.png"


def compute_per_class_wasserstein(
    *,
    latent_dim: int = 16,
    bln_epochs: int = 30,
    random_state: int = 42,
) -> pd.DataFrame:
    df_base = clean_dataset(load_ml_dataset(), random_state=random_state)
    rows: list[dict[str, object]] = []

    for profile in (2, 6, 15):
        print(f"Computing per-class Wasserstein for {profile} classes...", flush=True)
        df_k = apply_class_profile(df_base, num_classes=profile)
        split = prepare_bln_split(
            df_k,
            num_classes=profile,
            split_holdout_for_adv=True,
            balance_config=BalanceConfig(random_state=random_state),
            feature_selection_config=FeatureSelectionConfig(random_state=random_state),
            random_state=random_state,
        )

        bln_model = train_bln_encoder(
            split.X_train_bal,
            split.y_train_bal,
            n_classes=len(split.class_names),
            config=BLNTrainConfig(B=None, latent=latent_dim, epochs=bln_epochs, random_state=random_state),
            X_adv_nonmembers=split.X_holdout_adv,
            y_adv_nonmembers=split.y_holdout_adv,
        )

        Z_real = encode_latents(bln_model, split.X_mem_unique, add_noise=True)
        per_class_n = min(15_000, max(8_000, 90_000 // profile))
        gmm = ConditionalGMMGenerator(random_state=random_state).fit(Z_real, split.y_mem_unique)
        Z_synth, y_synth = gmm.sample(per_class_n)

        for cls_id, cls_name in enumerate(split.class_names):
            zr = Z_real[split.y_mem_unique == cls_id]
            zs = Z_synth[y_synth == cls_id]
            dists = [float(wasserstein_distance(zr[:, d], zs[:, d])) for d in range(Z_real.shape[1])]
            rows.append(
                {
                    "num_classes": profile,
                    "class_name": cls_name,
                    "real_unique_samples": int(len(zr)),
                    "synth_samples": int(len(zs)),
                    "mean_wasserstein": float(np.mean(dists)),
                }
            )

    return pd.DataFrame(rows)


def plot_per_class_wasserstein(df: pd.DataFrame, out_path: Path, show: bool = False) -> Path:
    palette = {2: "#2563eb", 6: "#059669", 15: "#d97706"}
    fig, ax = plt.subplots(figsize=(16.0, 6.6), dpi=150)

    x_positions: list[float] = []
    x_labels: list[str] = []
    divider_positions: list[float] = []
    cursor = 0.0
    max_w = float(df["mean_wasserstein"].max())

    for idx, num_cls in enumerate((2, 6, 15)):
        sub = df[df["num_classes"] == num_cls].sort_values("mean_wasserstein", ascending=False)
        if sub.empty:
            continue

        if idx > 0:
            divider_positions.append(cursor + 0.15)
            cursor += 1.3

        xs = [cursor + i for i in range(len(sub))]
        bars = ax.bar(
            xs,
            sub["mean_wasserstein"],
            width=0.72,
            label=f"{num_cls} classes (mean={sub['mean_wasserstein'].mean():.3f})",
            color=palette[num_cls],
            edgecolor="#111827",
            alpha=0.9,
        )
        for bar, val in zip(bars, sub["mean_wasserstein"], strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + max_w * 0.015,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

        x_positions.extend(xs)
        x_labels.extend(sub["class_name"].tolist())
        cursor += len(sub)

    for div_x in divider_positions:
        ax.axvline(div_x, color="#6b7280", linestyle=":", linewidth=1.5)

    overall_mean = float(df["mean_wasserstein"].mean())
    ax.axhline(overall_mean, color="red", linestyle="--", linewidth=1.8, label=f"Overall Mean ({overall_mean:.3f})")

    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, fontsize=11, rotation=32, ha="right")
    ax.tick_params(axis="y", labelsize=12)
    ax.set_ylim(0.0, max_w * 1.24)
    ax.set_title(
        "Per-Class Wasserstein Distance Across Scenarios (2, 6, 15 classes)",
        fontsize=16,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Class per Scenario (Real Latent vs. Synthetic Latent)", fontsize=13.5, labelpad=10)
    ax.set_ylabel("Mean Wasserstein Distance", fontsize=13.5, labelpad=10)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=11.5, ncol=2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute and plot per-class Wasserstein distance (BLN real vs GMM synthetic).")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Path to save/read per-class Wasserstein CSV.")
    parser.add_argument("--output", type=Path, default=DEFAULT_PLOT, help="Output PNG path.")
    parser.add_argument("--from-csv", action="store_true", help="Plot directly from existing CSV without retraining.")
    parser.add_argument("--show", action="store_true", help="Display plot interactively.")
    args = parser.parse_args()

    if args.from_csv and args.csv.is_file():
        df = pd.read_csv(args.csv)
    else:
        df = compute_per_class_wasserstein()
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.csv, index=False, encoding="utf-8")
        print(f"Saved CSV: {args.csv}")

    out_file = plot_per_class_wasserstein(df, args.output, show=args.show)
    print(f"Saved plot: {out_file}")


if __name__ == "__main__":
    main()
