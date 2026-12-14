import argparse
import sys
import time
from pathlib import Path

import pandas as pd

_SRC_DIR = Path(__file__).resolve().parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from bln import BLNTrainConfig, encode_latents, eps_from_B, train_bln_encoder
from lod_data import (
    VALID_CLASS_PROFILES,
    apply_class_profile,
    clean_dataset,
    load_dnn_dataset,
    load_ml_dataset,
    normalize_class_profile,
)
from mia import evaluate_bln_encoder, evaluate_downstream_models, prepare_bln_split
from mia.attacks import sample_balanced_mia_subsets
from training import AVAILABLE_MODELS, BalanceConfig, FeatureSelectionConfig

from .generator import ConditionalGMMGenerator
from .privacy_metrics import compute_dcr_and_fidelity
from .reporting import SyntheticExperimentRow, save_synthetic_report

DATASET_LOADERS = {
    "ml": load_ml_dataset,
    "dnn": load_dnn_dataset,
}

DEFAULT_SYNTHETIC_RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "synthetic_bln"


def _parse_models(models_arg: list[str] | None) -> list[str]:
    if not models_arg or "all" in [m.strip().lower() for m in models_arg]:
        return list(AVAILABLE_MODELS)

    selected: list[str] = []
    for item in models_arg:
        for part in item.split(","):
            key = part.strip().lower()
            if not key:
                continue
            if key not in AVAILABLE_MODELS:
                raise ValueError(f"Modelo inválido: {key!r}. Opções: {', '.join(AVAILABLE_MODELS)}")
            if key not in selected:
                selected.append(key)
    return selected


def run_synthetic_bln_experiment(
    dataset: str = "ml",
    num_classes: int | str = 6,
    *,
    models: list[str] | None = None,
    samples_per_class: int | None = None,
    latent_dim: int = 16,
    bln_epochs: int = 30,
    downstream_epochs: int = 25,
    max_gmm_components: int = 8,
    delta: float = 1e-6,
    min_samples_per_class: int = 3_000,
    max_samples_per_class: int = 20_000,
    mia_max_samples_per_side: int | None = 30_000,
    random_state: int = 42,
    output_dir: str | Path = DEFAULT_SYNTHETIC_RESULTS_DIR,
) -> list[SyntheticExperimentRow]:
    selected_dataset = dataset.strip().lower()
    if selected_dataset not in DATASET_LOADERS:
        raise ValueError(f"Dataset inválido: {dataset!r}. Use 'ml' ou 'dnn'.")

    profile = normalize_class_profile(num_classes)
    selected_models = _parse_models(models)

    print(f"\n[1/5] Carregando e limpando dataset '{selected_dataset}' ({profile} classes)...")
    df = clean_dataset(DATASET_LOADERS[selected_dataset](), random_state=random_state)
    df = apply_class_profile(df, num_classes=profile)

    print("[2/5] Preparando split congelado (60% treino / 20% holdout MIA / 20% teste)...")
    split = prepare_bln_split(
        df,
        num_classes=profile,
        split_holdout_for_adv=True,
        balance_config=BalanceConfig(
            min_samples_per_class=min_samples_per_class,
            max_samples_per_class=max_samples_per_class,
            random_state=random_state,
        ),
        feature_selection_config=FeatureSelectionConfig(random_state=random_state),
        random_state=random_state,
    )

    X_mem_eval, y_mem_eval, X_non_eval, y_non_eval = sample_balanced_mia_subsets(
        split.X_mem_unique,
        split.y_mem_unique,
        split.X_holdout_eval,
        split.y_holdout_eval,
        max_samples_per_side=mia_max_samples_per_side,
        random_state=random_state,
    )

    print(f"[3/5] Treinando BLN automático (latent={latent_dim}, epochs={bln_epochs})...")
    t0 = time.perf_counter()
    bln_model = train_bln_encoder(
        split.X_train_bal,
        split.y_train_bal,
        n_classes=len(split.class_names),
        config=BLNTrainConfig(
            B=None,
            latent=latent_dim,
            epochs=bln_epochs,
            random_state=random_state,
        ),
        X_adv_nonmembers=split.X_holdout_adv,
        y_adv_nonmembers=split.y_holdout_adv,
    )
    bln_time_s = time.perf_counter() - t0
    eff_B = bln_model.effective_B()
    eps = eps_from_B(eff_B, delta=delta)
    print(f"     -> B_efetivo={eff_B:.3f} | eps={eps:.3f} (delta={delta:.0e})")

    # Extrai latentes privatizados reais (pós-processamento DP)
    Z_mem_unique = encode_latents(bln_model, split.X_mem_unique, add_noise=True)
    Z_test = encode_latents(bln_model, split.X_test, add_noise=True)
    Z_mem_mia = encode_latents(bln_model, X_mem_eval, add_noise=True)
    Z_non_mia = encode_latents(bln_model, X_non_eval, add_noise=True)

    per_class = samples_per_class or min(15_000, max(8_000, 90_000 // profile))
    print(f"[4/5] Ajustando GMM Condicional em Z_mem_unique e gerando {per_class} latentes sintéticos/classe...")
    t_gen = time.perf_counter()
    gmm_gen = ConditionalGMMGenerator(max_components=max_gmm_components, random_state=random_state)
    gmm_gen.fit(Z_mem_unique, split.y_mem_unique)
    Z_synth, y_synth = gmm_gen.sample(per_class)
    gen_time_s = time.perf_counter() - t_gen

    comp_summary = {
        split.class_names[cid]: f"k={fit.n_components}({fit.covariance_type})"
        for cid, fit in sorted(gmm_gen.class_models.items())
    }
    print(f"     -> Componentes GMM por classe: {comp_summary} ({gen_time_s:.2f}s)")

    fid_priv = compute_dcr_and_fidelity(Z_synth, Z_mem_mia, Z_non_mia, random_state=random_state)
    print(
        f"     -> DCR(train/holdout)={fid_priv.dcr_train_median:.3f}/{fid_priv.dcr_holdout_median:.3f} "
        f"(ratio={fid_priv.dcr_ratio:.3f}) | Mean Wasserstein={fid_priv.mean_wasserstein:.4f}"
    )

    print(f"\n[5/5] Avaliando TSTR (treino em Z_synth -> teste real Z_test) + MIA para {len(selected_models)} modelos...")
    bln_row = evaluate_bln_encoder(
        bln_model,
        dataset=selected_dataset,
        num_classes=profile,
        regime="bln_auto",
        B=eff_B,
        eps=eps,
        latent_dim=latent_dim,
        X_test=split.X_test,
        y_test=split.y_test,
        X_mem=X_mem_eval,
        y_mem=y_mem_eval,
        X_non=X_non_eval,
        y_non=y_non_eval,
        train_samples=len(split.y_train_bal),
        train_time_s=bln_time_s,
    )
    print(
        f"     BLN_Encoder | BalAcc={bln_row.balanced_accuracy:.4f} | F1={bln_row.f1_macro:.4f} | "
        f"MIA_AUC={bln_row.mia_auc:.4f} | TPR@1%={bln_row.tpr_at_1pct_fpr:.4f} ({bln_time_s:.2f}s)"
    )

    downstream_rows = evaluate_downstream_models(
        selected_models,
        dataset=selected_dataset,
        num_classes=profile,
        regime="synthetic_bln_gmm",
        B=eff_B,
        eps=eps,
        latent_dim=latent_dim,
        X_train=Z_synth,
        y_train=y_synth,
        X_test=Z_test,
        y_test=split.y_test,
        X_mem=Z_mem_mia,
        y_mem=y_mem_eval,
        X_non=Z_non_mia,
        y_non=y_non_eval,
        epochs=downstream_epochs,
        random_state=random_state,
    )

    all_rows: list[SyntheticExperimentRow] = []
    for r in [bln_row, *downstream_rows]:
        all_rows.append(
            SyntheticExperimentRow(
                dataset=r.dataset,
                num_classes=r.num_classes,
                regime=r.regime,
                generator="bln_encoder" if r.model == "BLN_Encoder" else "gmm_latent",
                B=float(r.B or eff_B),
                eps=float(r.eps or eps),
                latent_dim=int(r.latent_dim or latent_dim),
                model=r.model,
                balanced_accuracy=r.balanced_accuracy,
                f1_macro=r.f1_macro,
                recall_macro=r.recall_macro,
                precision_macro=r.precision_macro,
                mia_auc=r.mia_auc,
                tpr_at_1pct_fpr=r.tpr_at_1pct_fpr,
                mia_advantage=r.mia_advantage,
                dcr_train_median=round(fid_priv.dcr_train_median, 4),
                dcr_holdout_median=round(fid_priv.dcr_holdout_median, 4),
                dcr_ratio=round(fid_priv.dcr_ratio, 4),
                mean_wasserstein=round(fid_priv.mean_wasserstein, 4),
                synthetic_samples=len(y_synth),
                test_samples=r.test_samples,
                train_time_s=r.train_time_s,
            )
        )

    csv_path, json_path = save_synthetic_report(
        all_rows,
        output_dir=output_dir,
        dataset=selected_dataset,
        num_classes=profile,
    )

    summary_df = pd.DataFrame([row.to_dict() for row in all_rows])
    print("\nResumo TSTR + MIA (Espaço Latente Sintético GMM sobre BLN):")
    print(
        summary_df[
            [
                "model",
                "balanced_accuracy",
                "f1_macro",
                "precision_macro",
                "recall_macro",
                "mia_auc",
                "tpr_at_1pct_fpr",
            ]
        ].to_string(index=False)
    )
    print(f"\nRelatórios salvos em:\n  - {csv_path}\n  - {json_path}")

    return all_rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Experimentos TSTR + MIA com espaço latente sintético (GMM sobre BLN).")
    parser.add_argument("-d", "--dataset", choices=["ml", "dnn"], default="ml", help="Versão do dataset (padrão: ml).")
    parser.add_argument("-c", "--classes", type=int, choices=list(VALID_CLASS_PROFILES), required=True, help="Perfil (2, 6 ou 15).")
    parser.add_argument("-m", "--models", nargs="+", default=["all"], help=f"Modelos: {', '.join(AVAILABLE_MODELS)}.")
    parser.add_argument("--samples-per-class", type=int, default=None, help="Amostras sintéticas por classe.")
    parser.add_argument("--latent", type=int, default=16, help="Dimensão latente do BLN (padrão: 16).")
    parser.add_argument("--bln-epochs", type=int, default=30, help="Épocas do BLN (padrão: 30).")
    parser.add_argument("--epochs", type=int, default=25, help="Épocas da MLP e DNN (padrão: 25).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_SYNTHETIC_RESULTS_DIR, help="Pasta de saída.")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória (padrão: 42).")
    args = parser.parse_args(argv)

    run_synthetic_bln_experiment(
        dataset=args.dataset,
        num_classes=args.classes,
        models=args.models,
        samples_per_class=args.samples_per_class,
        latent_dim=args.latent,
        bln_epochs=args.bln_epochs,
        downstream_epochs=args.epochs,
        random_state=args.seed,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
