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
from training import AVAILABLE_MODELS, BalanceConfig, FeatureSelectionConfig

from .attacks import sample_balanced_mia_subsets
from .evaluator import ParetoExperimentRow, evaluate_bln_encoder, evaluate_downstream_models
from .reporting import save_pareto_report
from .split import prepare_bln_split

DATASET_LOADERS = {
    "ml": load_ml_dataset,
    "dnn": load_dnn_dataset,
}

DEFAULT_MIA_RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "bln_mia"
DEFAULT_B_SWEEP: tuple[float, ...] = (0.25, 1.0, 4.0, 16.0, 64.0)


def _select_dataset() -> str:
    options = {"1": "ml", "ml": "ml", "2": "dnn", "dnn": "dnn"}
    print("Selecione a versão do dataset para experimento BLN + MIA:")
    print("  1 - ML_dataset (ML-EdgeIIoT-dataset.csv)")
    print("  2 - DNN_dataset (DNN-EdgeIIoT-dataset.csv)")
    while True:
        choice = input("Dataset [1/2 ou ml/dnn]: ").strip().lower()
        if choice in options:
            return options[choice]
        print("Opção inválida. Escolha 1 (ml) ou 2 (dnn).")


def _select_classes() -> int:
    print("\nSelecione o perfil de classes:")
    print("  2  - 2 classes (Normal vs Attack)")
    print("  6  - 6 classes (Normal + 5 categorias)")
    print("  15 - 15 classes (todas as classes originais)")
    while True:
        choice = input("Perfil [2/6/15]: ").strip()
        try:
            return normalize_class_profile(choice)
        except ValueError:
            print("Opção inválida. Escolha 2, 6 ou 15.")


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


def run_bln_mia_experiment(
    dataset: str | None = None,
    num_classes: int | str | None = None,
    *,
    b_values: tuple[float, ...] | list[float] = DEFAULT_B_SWEEP,
    models: list[str] | None = None,
    include_baseline: bool = False,
    auto_noise: bool = True,
    skip_sweep: bool = True,
    latent_dim: int = 16,
    bln_epochs: int = 30,
    downstream_epochs: int = 25,
    lam: float = 0.0,
    delta: float = 1e-6,
    min_samples_per_class: int = 3_000,
    max_samples_per_class: int = 20_000,
    mia_max_samples_per_side: int | None = 30_000,
    random_state: int = 42,
    output_dir: str | Path = DEFAULT_MIA_RESULTS_DIR,
) -> list[ParetoExperimentRow]:
    selected_dataset = (dataset or _select_dataset()).strip().lower()
    if selected_dataset not in DATASET_LOADERS:
        raise ValueError(f"Dataset inválido: {selected_dataset!r}. Use 'ml' ou 'dnn'.")

    profile = normalize_class_profile(num_classes) if num_classes is not None else _select_classes()
    selected_models = _parse_models(models)

    print(f"\n[1/4] Carregando e limpando dataset '{selected_dataset}' ({profile} classes)...")
    df = clean_dataset(DATASET_LOADERS[selected_dataset](), random_state=random_state)
    df = apply_class_profile(df, num_classes=profile)

    print("[2/4] Preparando split congelado (60% treino / 20% holdout MIA / 20% teste)...")
    split = prepare_bln_split(
        df,
        num_classes=profile,
        split_holdout_for_adv=(auto_noise or lam > 0),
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

    print(
        f"Features selecionadas: {len(split.feature_names)} / {split.total_features_before_selection} | "
        f"Treino bal.: {len(split.y_train_bal)} | Membros únicos MIA: {len(y_mem_eval)} | "
        f"Holdout MIA: {len(y_non_eval)} | Teste: {len(split.y_test)}"
    )

    all_rows: list[ParetoExperimentRow] = []

    if include_baseline:
        print("\n[3/4] Baseline SEM BLN (utilidade + MIA nos 7 modelos sobre features originais)...")
        baseline_rows = evaluate_downstream_models(
            selected_models,
            dataset=selected_dataset,
            num_classes=profile,
            regime="baseline",
            B=None,
            eps=None,
            latent_dim=None,
            X_train=split.X_train_bal,
            y_train=split.y_train_bal,
            X_test=split.X_test,
            y_test=split.y_test,
            X_mem=X_mem_eval,
            y_mem=y_mem_eval,
            X_non=X_non_eval,
            y_non=y_non_eval,
            epochs=downstream_epochs,
            random_state=random_state,
        )
        all_rows.extend(baseline_rows)

    sweep_targets: list[tuple[str, float | None]] = []
    if auto_noise:
        sweep_targets.append(("bln_auto", None))
    if not skip_sweep:
        sweep_targets.extend(("bln", float(b_val)) for b_val in b_values)

    print(f"\n[4/4] Executando BLN (DP-ALN Tabular): {sweep_targets} | latent={latent_dim}...")
    for regime_name, b_val in sweep_targets:
        label_str = "AUTO (sem B fixo)" if b_val is None else f"B={b_val}"
        print(f"\n  === BLN {label_str} ===")

        t0 = time.perf_counter()
        bln_cfg = BLNTrainConfig(
            B=b_val,
            latent=latent_dim,
            epochs=bln_epochs,
            lam=lam,
            random_state=random_state,
        )
        bln_model = train_bln_encoder(
            split.X_train_bal,
            split.y_train_bal,
            n_classes=len(split.class_names),
            config=bln_cfg,
            X_adv_nonmembers=split.X_holdout_adv,
            y_adv_nonmembers=split.y_holdout_adv,
        )
        bln_time_s = time.perf_counter() - t0

        eff_B = bln_model.effective_B()
        eps = eps_from_B(eff_B, delta=delta)
        print(f"     -> B_efetivo={eff_B:.3f} | eps={eps:.3f} (delta={delta:.0e})")

        bln_row = evaluate_bln_encoder(
            bln_model,
            dataset=selected_dataset,
            num_classes=profile,
            regime=regime_name,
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
        all_rows.append(bln_row)
        print(
            f"     BLN_Encoder | BalAcc={bln_row.balanced_accuracy:.4f} | F1={bln_row.f1_macro:.4f} | "
            f"MIA_AUC={bln_row.mia_auc:.4f} | TPR@1%={bln_row.tpr_at_1pct_fpr:.4f} ({bln_time_s:.2f}s)"
        )

        # Extrai latentes privatizados (pós-processamento DP) para treinar e validar os modelos downstream
        Z_train = encode_latents(bln_model, split.X_train_bal, add_noise=True)
        Z_test = encode_latents(bln_model, split.X_test, add_noise=True)
        Z_mem = encode_latents(bln_model, X_mem_eval, add_noise=True)
        Z_non = encode_latents(bln_model, X_non_eval, add_noise=True)

        downstream_rows = evaluate_downstream_models(
            selected_models,
            dataset=selected_dataset,
            num_classes=profile,
            regime=regime_name,
            B=eff_B,
            eps=eps,
            latent_dim=latent_dim,
            X_train=Z_train,
            y_train=split.y_train_bal,
            X_test=Z_test,
            y_test=split.y_test,
            X_mem=Z_mem,
            y_mem=y_mem_eval,
            X_non=Z_non,
            y_non=y_non_eval,
            epochs=downstream_epochs,
            random_state=random_state,
        )
        all_rows.extend(downstream_rows)

    csv_path, json_path = save_pareto_report(
        all_rows,
        output_dir=output_dir,
        dataset=selected_dataset,
        num_classes=profile,
    )

    summary_df = pd.DataFrame([r.to_dict() for r in all_rows])
    print("\nResumo Pareto (Utilidade x Privacidade):")
    print(
        summary_df[
            [
                "regime",
                "B",
                "eps",
                "model",
                "balanced_accuracy",
                "f1_macro",
                "mia_auc",
                "tpr_at_1pct_fpr",
            ]
        ].to_string(index=False)
    )
    print(f"\nRelatórios MIA/Pareto salvos em:\n  - {csv_path}\n  - {json_path}")

    return all_rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Experimentos BLN (DP-ALN Tabular) + validação MIA.")
    parser.add_argument("-d", "--dataset", choices=["ml", "dnn"], help="Versão do dataset ('ml' ou 'dnn').")
    parser.add_argument(
        "-c",
        "--classes",
        type=int,
        choices=list(VALID_CLASS_PROFILES),
        help="Perfil de classes (2, 6 ou 15).",
    )
    parser.add_argument(
        "-B",
        "--Bs",
        type=float,
        nargs="+",
        default=list(DEFAULT_B_SWEEP),
        help="Valores do orçamento B para varredura de Pareto (padrão: 0.25 1 4 16 64).",
    )
    parser.add_argument(
        "-m",
        "--models",
        nargs="+",
        default=["all"],
        help=f"Modelos downstream ('all' ou lista entre: {', '.join(AVAILABLE_MODELS)}).",
    )
    parser.add_argument("--include-baseline", action="store_true", help="Inclui baseline sem BLN para comparação.")
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Executa varredura nos valores fixos de --Bs além/no lugar do modo automático.",
    )
    parser.add_argument(
        "--no-auto",
        action="store_true",
        help="Desativa o modo automático (use junto com --sweep).",
    )
    parser.add_argument("--latent", type=int, default=16, help="Dimensão latente do encoder BLN (padrão: 16).")
    parser.add_argument("--bln-epochs", type=int, default=30, help="Épocas do encoder BLN (padrão: 30).")
    parser.add_argument("--epochs", type=int, default=25, help="Épocas de MLP e DNN downstream (padrão: 25).")
    parser.add_argument("--lam", type=float, default=0.0, help="Peso do adversário MIA no treino do BLN (padrão: 0.0).")
    parser.add_argument("--delta", type=float, default=1e-6, help="Parâmetro delta da DP gaussiana (padrão: 1e-6).")
    parser.add_argument(
        "--mia-max-samples",
        type=int,
        default=30_000,
        help="Máximo de amostras por lado (membros vs não-membros) no MIA (padrão: 30000).",
    )
    parser.add_argument("--min-samples", type=int, default=3_000, help="Piso de amostras por classe no treino.")
    parser.add_argument("--max-samples", type=int, default=20_000, help="Teto de amostras por classe no treino.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MIA_RESULTS_DIR, help="Pasta de saída dos resultados.")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória (padrão: 42).")
    args = parser.parse_args(argv)

    run_bln_mia_experiment(
        dataset=args.dataset,
        num_classes=args.classes,
        b_values=args.Bs,
        models=args.models,
        include_baseline=args.include_baseline,
        auto_noise=not args.no_auto,
        skip_sweep=not args.sweep,
        latent_dim=args.latent,
        bln_epochs=args.bln_epochs,
        downstream_epochs=args.epochs,
        lam=args.lam,
        delta=args.delta,
        min_samples_per_class=args.min_samples,
        max_samples_per_class=args.max_samples,
        mia_max_samples_per_side=args.mia_max_samples,
        random_state=args.seed,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
