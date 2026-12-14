import pandas as pd
from sklearn.utils import shuffle

DROP_COLUMNS = [
    "frame.time",
    "ip.src_host",
    "ip.dst_host",
    "arp.src.proto_ipv4",
    "arp.dst.proto_ipv4",
    "http.file_data",
    "http.request.full_uri",
    "icmp.transmit_timestamp",
    "http.request.uri.query",
    "tcp.options",
    "tcp.payload",
    "tcp.srcport",
    "tcp.dstport",
    "udp.port",
    "mqtt.msg",
]


def clean_dataset(df: pd.DataFrame, random_state: int | None = None) -> pd.DataFrame:
    df_clean = df.drop(columns=DROP_COLUMNS, errors="ignore")
    df_clean = df_clean.dropna(axis=0, how="any")
    df_clean = df_clean.drop_duplicates(subset=None, keep="first")
    df_clean = shuffle(df_clean, random_state=random_state)
    return df_clean
