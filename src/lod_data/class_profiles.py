from typing import Literal

import pandas as pd

ClassProfile = Literal[2, 6, 15]
VALID_CLASS_PROFILES: tuple[int, ...] = (2, 6, 15)

# Taxonomia oficial de 6 classes do Edge-IIoTset (Normal + 5 categorias de ataque)
SIX_CLASS_MAPPING: dict[str, str] = {
    "Normal": "Normal",
    "DDoS_HTTP": "DoS_DDoS",
    "DDoS_ICMP": "DoS_DDoS",
    "DDoS_TCP": "DoS_DDoS",
    "DDoS_UDP": "DoS_DDoS",
    "Fingerprinting": "Information_gathering",
    "Port_Scanning": "Information_gathering",
    "Vulnerability_scanner": "Information_gathering",
    "MITM": "MITM",
    "SQL_injection": "Injection",
    "Uploading": "Injection",
    "XSS": "Injection",
    "Backdoor": "Malware",
    "Password": "Malware",
    "Ransomware": "Malware",
}

CLASS_PROFILE_LABELS: dict[int, tuple[str, ...]] = {
    2: ("Normal", "Attack"),
    6: (
        "Normal",
        "DoS_DDoS",
        "Information_gathering",
        "MITM",
        "Injection",
        "Malware",
    ),
    15: (
        "Normal",
        "Backdoor",
        "DDoS_HTTP",
        "DDoS_ICMP",
        "DDoS_TCP",
        "DDoS_UDP",
        "Fingerprinting",
        "MITM",
        "Password",
        "Port_Scanning",
        "Ransomware",
        "SQL_injection",
        "Uploading",
        "Vulnerability_scanner",
        "XSS",
    ),
}


def normalize_class_profile(num_classes: int | str) -> ClassProfile:
    if isinstance(num_classes, str):
        cleaned = num_classes.strip().lower().replace("_classes", "").replace("classes", "").strip()
        if not cleaned.isdigit():
            raise ValueError(f"Perfil de classes inválido: {num_classes!r}. Use 2, 6 ou 15.")
        value = int(cleaned)
    else:
        value = int(num_classes)

    if value not in VALID_CLASS_PROFILES:
        raise ValueError(f"Perfil de classes inválido: {num_classes!r}. Use 2, 6 ou 15.")

    return value  # type: ignore[return-value]


def apply_class_profile(
    df: pd.DataFrame,
    num_classes: int | str = 15,
    target_col: str = "Attack_type",
) -> pd.DataFrame:
    profile = normalize_class_profile(num_classes)

    if target_col not in df.columns:
        raise KeyError(f"Coluna alvo {target_col!r} não encontrada no DataFrame.")

    df_profiled = df.copy()

    if profile == 2:
        df_profiled[target_col] = df_profiled[target_col].where(
            df_profiled[target_col] == "Normal",
            "Attack",
        )
    elif profile == 6:
        unmapped = set(df_profiled[target_col].unique()) - set(SIX_CLASS_MAPPING)
        if unmapped:
            raise ValueError(f"Classes sem mapeamento para perfil 6: {sorted(unmapped)}")
        df_profiled[target_col] = df_profiled[target_col].map(SIX_CLASS_MAPPING)

    return df_profiled
