import argparse
import sys
from pathlib import Path

import pandas as pd

_SRC_DIR = Path(__file__).resolve().parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from lod_data.class_profiles import VALID_CLASS_PROFILES, apply_class_profile, normalize_class_profile
from lod_data.clean_data import clean_dataset
from lod_data.load_dnn_dataset import load_dnn_dataset
from lod_data.load_ml_dataset import load_ml_dataset

DATASET_LOADERS = {
    "ml": load_ml_dataset,
    "dnn": load_dnn_dataset,
}


def select_dataset_interactively() -> str:
    options = {
        "1": "ml",
        "ml": "ml",
        "ml_dataset": "ml",
        "2": "dnn",
        "dnn": "dnn",
        "dnn_dataset": "dnn",
    }

    print("Selecione qual versão do Edge-IIoTset deseja carregar:")
    print("  1 - ML_dataset (ML-EdgeIIoT-dataset.csv)")
    print("  2 - DNN_dataset (DNN-EdgeIIoT-dataset.csv)")

    while True:
        choice = input("Digite sua escolha [1/2 ou ml/dnn]: ").strip().lower()
        if choice in options:
            return options[choice]
        print("Opção inválida. Escolha 1 (ml) ou 2 (dnn).")


def select_class_profile_interactively() -> int:
    print("\nSelecione o perfil de classes:")
    print("  2  - 2 classes (Normal vs Attack)")
    print("  6  - 6 classes (Normal + 5 categorias de ataque)")
    print("  15 - 15 classes (Normal + 14 tipos de ataque originais)")

    while True:
        choice = input("Digite sua escolha [2/6/15]: ").strip()
        try:
            return normalize_class_profile(choice)
        except ValueError:
            print("Opção inválida. Escolha 2, 6 ou 15.")


def run_pipeline(dataset: str | None = None, num_classes: int | str | None = None) -> pd.DataFrame:
    selected = (dataset or select_dataset_interactively()).strip().lower()
    if selected not in DATASET_LOADERS:
        raise ValueError(f"Dataset inválido: {selected!r}. Use 'ml' ou 'dnn'.")

    profile = normalize_class_profile(num_classes) if num_classes is not None else select_class_profile_interactively()

    df = DATASET_LOADERS[selected]()
    df = clean_dataset(df)
    df = apply_class_profile(df, num_classes=profile)

    print(f"\nDataset: {selected.upper()} | Perfil: {profile} classes")

    print("\nDistribuição das classes:")
    print(df["Attack_type"].value_counts())

    print("\nValores nulos após limpeza:")
    print(df.isna().sum())

    print("\n5 primeiras linhas:")
    print(df.head(5))

    rows, cols = df.shape
    print(f"\nNúmero de linhas: {rows}")
    print(f"Número de colunas: {cols}")

    return df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Carrega e limpa o dataset Edge-IIoTset.")
    parser.add_argument(
        "-d",
        "--dataset",
        choices=["ml", "dnn"],
        help="Versão do dataset para carregar ('ml' ou 'dnn'). Se omitido, pergunta interativamente.",
    )
    parser.add_argument(
        "-c",
        "--classes",
        type=int,
        choices=list(VALID_CLASS_PROFILES),
        help="Perfil de classes (2, 6 ou 15). Se omitido, pergunta interativamente.",
    )
    args = parser.parse_args(argv)
    run_pipeline(dataset=args.dataset, num_classes=args.classes)


if __name__ == "__main__":
    main()

