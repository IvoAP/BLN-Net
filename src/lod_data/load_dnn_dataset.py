from pathlib import Path

import kagglehub
import pandas as pd

from .class_profiles import apply_class_profile

DATASET_SLUG = "mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot"
DNN_RELATIVE_PATH = Path("Edge-IIoTset dataset") / "Selected dataset for ML and DL" / "DNN-EdgeIIoT-dataset.csv"


def load_dnn_dataset(num_classes: int | str | None = None) -> pd.DataFrame:
    path = kagglehub.dataset_download(DATASET_SLUG)
    print("Path to dataset files:", path)

    csv_path = Path(path) / DNN_RELATIVE_PATH
    if not csv_path.is_file():
        raise FileNotFoundError(f"Arquivo DNN_dataset não encontrado em: {csv_path}")

    df = pd.read_csv(csv_path, low_memory=False)
    if num_classes is not None:
        df = apply_class_profile(df, num_classes=num_classes)
    return df


if __name__ == "__main__":
    df_dnn = load_dnn_dataset()
    print(df_dnn.head(5))
    print(f"Linhas: {df_dnn.shape[0]}, Colunas: {df_dnn.shape[1]}")
