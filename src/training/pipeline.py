import argparse
import sys
import time
from pathlib import Path

import pandas as pd

_SRC_DIR = Path(__file__).resolve().parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from lod_data import (
    VALID_CLASS_PROFILES,
    apply_class_profile,
    clean_dataset,
    load_dnn_dataset,
    load_ml_dataset,
    normalize_class_profile,
)

from .balancing import BalanceConfig
from .feature_selection import FeatureSelectionConfig
from .metrics import EvaluationResult, compute_classification_metrics, save_metrics_report
from .models import AVAILABLE_MODELS, create_model
from .preprocess import prepare_training_data

DATASET_LOADERS = {
    "ml": load_ml_dataset,
    "dnn": load_dnn_dataset,
}

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def _select_dataset() -> str:
    options = {"1": "ml", "ml": "ml", "2": "dnn", "dnn": "dnn"}
    print("Selecione a versão do dataset para treinamento:")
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


def run_training_pipeline(
    dataset: str | None = None,
    num_classes: int | str | None = None,
    models: list[str] | None = None,
    *,
    min_samples_per_class: int = 3_000,
    max_samples_per_class: int = 20_000,
    feature_selection: str = "auto",
    use_class_weights: bool = False,
    epochs: int = 25,
    test_size: float = 0.2,
    random_state: int = 42,
    output_dir: str | Path = DEFAULT_RESULTS_DIR,
) -> list[EvaluationResult]:
    selected_dataset = (dataset or _select_dataset()).strip().lower()
    if selected_dataset not in DATASET_LOADERS:
        raise ValueError(f"Dataset inválido: {selected_dataset!r}. Use 'ml' ou 'dnn'.")

    profile = normalize_class_profile(num_classes) if num_classes is not None else _select_classes()
    selected_models = _parse_models(models)

    print(f"\n[1/4] Carregando e limpando dataset '{selected_dataset}' ({profile} classes)...")
    df = clean_dataset(DATASET_LOADERS[selected_dataset](), random_state=random_state)
    df = apply_class_profile(df, num_classes=profile)

    print(
        f"[2/4] Preparando split estratificado, encoding, escala, balanceamento híbrido "
        f"e seleção de features ({feature_selection})..."
    )
    balance_cfg = BalanceConfig(
        min_samples_per_class=min_samples_per_class,
        max_samples_per_class=max_samples_per_class,
        random_state=random_state,
    )
    fs_cfg = FeatureSelectionConfig(mode=feature_selection, random_state=random_state)
    prepared = prepare_training_data(
        df,
        num_classes=profile,
        test_size=test_size,
        balance_config=balance_cfg,
        feature_selection_config=fs_cfg,
        random_state=random_state,
    )

    print("\nDistribuição no treino ANTES do balanceamento:")
    for cls_name, count in prepared.train_counts_before.items():
        print(f"  {cls_name}: {count}")

    print("\nDistribuição no treino APÓS o balanceamento híbrido:")
    for cls_name, count in prepared.train_counts_after.items():
        print(f"  {cls_name}: {count}")

    print(
        f"\nFeatures selecionadas automaticamente: {len(prepared.feature_names)} / "
        f"{prepared.total_features_before_selection}"
    )
    print(
        f"Shapes -> X_train: {prepared.X_train.shape} | X_test: {prepared.X_test.shape} | "
        f"Classes: {len(prepared.class_names)}"
    )

    print(f"\n[3/4] Treinando modelos: {', '.join(m.upper() for m in selected_models)}")
    results: list[EvaluationResult] = []
    fit_weights = prepared.class_weights if use_class_weights else None
    for model_key in selected_models:
        model = create_model(model_key, epochs=epochs, random_state=random_state)
        print(f"  -> Treinando {model.name}...", flush=True)

        t0 = time.perf_counter()
        model.fit(prepared.X_train, prepared.y_train, class_weights=fit_weights)
        train_time_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = model.predict(prepared.X_test)
        predict_time_s = time.perf_counter() - t1

        result = compute_classification_metrics(
            prepared.y_test,
            y_pred,
            dataset=selected_dataset,
            num_classes=profile,
            model=model.name,
            train_samples=len(prepared.y_train),
            test_samples=len(prepared.y_test),
            train_time_s=train_time_s,
            predict_time_s=predict_time_s,
        )
        results.append(result)
        print(
            f"     {model.name}: BalAcc={result.balanced_accuracy:.4f} | "
            f"F1-Macro={result.f1_macro:.4f} | Recall-Macro={result.recall_macro:.4f} | "
            f"Precision-Macro={result.precision_macro:.4f} ({train_time_s:.2f}s)"
        )

    print("\n[4/4] Salvando métricas...")
    csv_path, json_path = save_metrics_report(
        results,
        output_dir=output_dir,
        dataset=selected_dataset,
        num_classes=profile,
    )

    summary_df = pd.DataFrame([r.to_dict() for r in results])
    print("\nResumo dos resultados:")
    print(
        summary_df[
            [
                "model",
                "balanced_accuracy",
                "f1_macro",
                "recall_macro",
                "precision_macro",
                "train_time_s",
            ]
        ].to_string(index=False)
    )
    print(f"\nArquivos salvos em:\n  - {csv_path}\n  - {json_path}")

    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pipeline de treinamento BLN-Net (Edge-IIoTset).")
    parser.add_argument("-d", "--dataset", choices=["ml", "dnn"], help="Versão do dataset ('ml' ou 'dnn').")
    parser.add_argument(
        "-c",
        "--classes",
        type=int,
        choices=list(VALID_CLASS_PROFILES),
        help="Perfil de classes (2, 6 ou 15).",
    )
    parser.add_argument(
        "-m",
        "--models",
        nargs="+",
        default=["all"],
        help=f"Modelos para treinar ('all' ou lista entre: {', '.join(AVAILABLE_MODELS)}).",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=3_000,
        help="Piso de amostras por classe no treino após balanceamento (padrão: 3000).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=20_000,
        help="Teto máximo de amostras por classe no treino após balanceamento (padrão: 20000).",
    )
    parser.add_argument(
        "--feature-selection",
        choices=["auto", "none"],
        default="auto",
        help="Seleção automática de features no treino ('auto' = VarianceThreshold + RF 99.9%%; padrão: auto).",
    )
    parser.add_argument(
        "--use-class-weights",
        action="store_true",
        help="Repondera a loss na MLP/DNN além da reamostragem (desativado por padrão para evitar dupla penalização).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="Número de épocas para MLP e DNN (padrão: 25).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Diretório de saída para CSV/JSON das métricas (padrão: ./results).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória (padrão: 42).")
    args = parser.parse_args(argv)

    run_training_pipeline(
        dataset=args.dataset,
        num_classes=args.classes,
        models=args.models,
        min_samples_per_class=args.min_samples,
        max_samples_per_class=args.max_samples,
        feature_selection=args.feature_selection,
        use_class_weights=args.use_class_weights,
        epochs=args.epochs,
        random_state=args.seed,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
