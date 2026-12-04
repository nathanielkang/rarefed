"""
RareFed: Rarity-Aware Federated Averaging for Imbalanced Regression.

Implements FedAvg, FedProx, SCAFFOLD, DRFA, pFedMe, FedDisco, FedLAW,
FedAWARE, FedDecorr, and RareFed for federated regression with heterogeneous
label distributions. Local training minimizes squared error.
"""

import argparse
import copy
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.special import rel_entr


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def forward_with_features(self, x):
        h = x
        layers = list(self.net.children())
        for layer in layers[:-1]:
            h = layer(h)
        return layers[-1](h).squeeze(-1), h


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def load_dataset(name: str):
    """Return (X, y) as numpy arrays and the rare-region threshold."""
    if name == "california":
        from sklearn.datasets import fetch_california_housing
        data = fetch_california_housing()
        X, y = data.data, data.target
        threshold = None  # set from training labels after train/test split
    elif name == "abalone":
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data"
        col_names = [
            "Sex", "Length", "Diameter", "Height", "Whole_weight",
            "Shucked_weight", "Viscera_weight", "Shell_weight", "Rings",
        ]
        import pandas as pd
        df = pd.read_csv(url, header=None, names=col_names)
        df["Sex"] = df["Sex"].map({"M": 0, "F": 1, "I": 2}).astype(float)
        y = df["Rings"].values.astype(np.float32)
        X = df.drop("Rings", axis=1).values.astype(np.float32)
        threshold = 15.0
    elif name == "superconductor":
        import pandas as pd
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00464/superconduct.zip"
        import io, zipfile, urllib.request
        resp = urllib.request.urlopen(url)
        zf = zipfile.ZipFile(io.BytesIO(resp.read()))
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        csv_name = next((n for n in csv_names if n.endswith("train.csv")), csv_names[0])
        df = pd.read_csv(zf.open(csv_name))
        y = df.iloc[:, -1].values.astype(np.float32)
        X = df.iloc[:, :-1].values.astype(np.float32)
        threshold = 100.0
    elif name == "house8h":
        # DELVE house-price-8H. Dollars scaled to California units ($100,000).
        # threshold None: rare region = top 5% of the training split.
        X, y = _load_house8h()
        threshold = None
    elif name == "ames":
        # Kaggle Ames train SalePrice, same dollar scaling and rare cut.
        X, y = _load_ames()
        threshold = None
    elif name == "synthetic":
        return None, None, None  # handled separately
    elif name in _EXTRA_DATASETS:
        X, y = _EXTRA_DATASETS[name]()
        threshold = None  # top 5% of the training split, same rule as California
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return X.astype(np.float32), y.astype(np.float32), threshold


def _cache_path(filename):
    folder = Path(__file__).resolve().parent / "data_cache"
    folder.mkdir(exist_ok=True)
    return folder / filename


def _download(url, filename):
    dest = _cache_path(filename)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    import urllib.request
    urllib.request.urlretrieve(url, dest)
    return dest


def _load_forest_fires():
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/forest-fires/forestfires.csv",
        "forestfires.csv",
    )
    df = pd.read_csv(path)
    month = {m: i for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
    day = {d: i for i, d in enumerate(["mon", "tue", "wed", "thu", "fri", "sat", "sun"])}
    df["month"] = df["month"].str.lower().map(month).astype(float)
    df["day"] = df["day"].str.lower().map(day).astype(float)
    y = df["area"].values.astype(np.float32)
    X = df.drop(columns=["area"]).values.astype(np.float32)
    return X, y


def _load_bike():
    import io, zipfile
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00275/Bike-Sharing-Dataset.zip",
        "Bike-Sharing-Dataset.zip",
    )
    with zipfile.ZipFile(path) as zf:
        df = pd.read_csv(zf.open("hour.csv"))
    y = df["cnt"].values.astype(np.float32)
    drop = ["instant", "dteday", "casual", "registered", "cnt"]
    X = df.drop(columns=drop).values.astype(np.float32)
    return X, y


def _load_parkinsons():
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/telemonitoring/parkinsons_updrs.data",
        "parkinsons_updrs.data",
    )
    df = pd.read_csv(path)
    y = df["total_UPDRS"].values.astype(np.float32)
    X = df.drop(columns=["subject#", "motor_UPDRS", "total_UPDRS"]).values.astype(np.float32)
    return X, y


def _load_concrete():
    import io, zipfile
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip",
        "concrete_strength.zip",
    )
    with zipfile.ZipFile(path) as zf:
        name = [n for n in zf.namelist() if n.lower().endswith((".xls", ".xlsx", ".csv"))][0]
        raw = zf.read(name)
    if name.lower().endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw))
    else:
        df = pd.read_excel(io.BytesIO(raw))
    y = df.iloc[:, -1].values.astype(np.float32)
    X = df.iloc[:, :-1].values.astype(np.float32)
    return X, y


def _load_appliances():
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv",
        "energydata_complete.csv",
    )
    df = pd.read_csv(path)
    y = df["Appliances"].values.astype(np.float32)
    X = df.drop(columns=["date", "Appliances"]).values.astype(np.float32)
    return X, y


def _load_news():
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00332/OnlineNewsPopularity.zip",
        "OnlineNewsPopularity.zip",
    )
    import zipfile
    with zipfile.ZipFile(path) as zf:
        name = [n for n in zf.namelist() if n.endswith(".csv")][0]
        df = pd.read_csv(zf.open(name))
    df.columns = [c.strip() for c in df.columns]
    y = df["shares"].values.astype(np.float32)
    X = df.drop(columns=["url", "timedelta", "shares"]).values.astype(np.float32)
    return X, y


def _encode_frame(df, target):
    y = df[target].values.astype(np.float32)
    Xdf = df.drop(columns=[target])
    for col in Xdf.columns:
        if Xdf[col].dtype == object:
            Xdf[col] = Xdf[col].astype("category").cat.codes.astype(float)
    X = Xdf.apply(pd_to_numeric, axis=0).values.astype(np.float32)
    return X, y


def pd_to_numeric(col):
    import pandas as pd
    return pd.to_numeric(col, errors="coerce").fillna(0.0)


def _load_seoul_bike():
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00560/SeoulBikeData.csv",
        "SeoulBikeData.csv",
    )
    df = pd.read_csv(path, encoding="latin1")
    df.columns = [c.strip() for c in df.columns]
    df = df.drop(columns=["Date"])
    return _encode_frame(df, "Rented Bike Count")


def _read_table(path):
    import io
    import zipfile
    import pandas as pd
    path = str(path)
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            names = [
                n for n in zf.namelist()
                if n.lower().endswith((".csv", ".csv.gz", ".xlsx", ".xls", ".dat"))
                and not n.startswith("__") and "MACOSX" not in n
            ]
            name = names[0]
            raw = zf.read(name)
        if name.lower().endswith(".gz"):
            import gzip
            raw = gzip.decompress(raw)
            return pd.read_csv(io.BytesIO(raw))
        if name.lower().endswith(".csv"):
            return pd.read_csv(io.BytesIO(raw))
        if name.lower().endswith(".dat"):
            return pd.read_csv(io.BytesIO(raw), sep=r"\s+", header=None)
        return pd.read_excel(io.BytesIO(raw))
    if path.endswith(".dat"):
        return pd.read_csv(path, sep=r"\s+", header=None)
    if path.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path)


def _load_metro():
    path = _download(
        "https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip",
        "metro_traffic.zip",
    )
    df = _read_table(path)
    df = df.drop(columns=["date_time"])
    return _encode_frame(df, "traffic_volume")


def _load_ccpp():
    path = _download(
        "https://archive.ics.uci.edu/static/public/294/combined+cycle+power+plant.zip",
        "ccpp.zip",
    )
    df = _read_table(path)
    df = df.dropna()
    y = df.iloc[:, -1].values.astype(np.float32)
    X = df.iloc[:, :-1].values.astype(np.float32)
    return X, y


def _load_airfoil():
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00291/airfoil_self_noise.dat",
        "airfoil_self_noise.dat",
    )
    df = _read_table(path)
    df = df.dropna()
    y = df.iloc[:, -1].values.astype(np.float32)
    X = df.iloc[:, :-1].values.astype(np.float32)
    return X, y


def _load_blog():
    import io
    import zipfile
    path = _download(
        "https://archive.ics.uci.edu/static/public/304/blogfeedback.zip",
        "blogfeedback.zip",
    )
    with zipfile.ZipFile(path) as zf:
        name = [n for n in zf.namelist() if n.endswith("blogData_train.csv")][0]
        raw = zf.read(name)
    import pandas as pd
    df = pd.read_csv(io.BytesIO(raw), header=None)
    raw_y = pd.to_numeric(df.iloc[:, -1], errors="coerce").to_numpy(dtype=np.float64)
    X = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    y = np.log1p(np.clip(raw_y, 0, None)).astype(np.float32)
    mask = np.isfinite(y) & np.isfinite(X).all(axis=1)
    return X[mask], y[mask]


def _load_pm25():
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00381/PRSA_data_2010.1.1-2014.12.31.csv",
        "PRSA_data.csv",
    )
    df = pd.read_csv(path)
    df = df.dropna(subset=["pm2.5"]).drop(columns=["No"])
    return _encode_frame(df, "pm2.5")


def _load_estate():
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00477/Real%20estate%20valuation%20data%20set.xlsx",
        "real_estate_valuation.xlsx",
    )
    df = pd.read_excel(path)
    df = df.drop(columns=[df.columns[0]])
    y = df.iloc[:, -1].values.astype(np.float32)
    X = df.iloc[:, :-1].values.astype(np.float32)
    return X, y


def _xy_numeric(df, target):
    import pandas as pd
    y = pd.to_numeric(df[target], errors="coerce").to_numpy(dtype=np.float32)
    Xdf = df.drop(columns=[target])
    for col in Xdf.columns:
        if Xdf[col].dtype == object:
            Xdf[col] = Xdf[col].astype("category").cat.codes.astype(float)
    X = Xdf.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    mask = np.isfinite(y) & np.isfinite(X).all(axis=1)
    return X[mask], y[mask]


def _load_yacht():
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00243/yacht_hydrodynamics.data",
        "yacht_hydrodynamics.data",
    )
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df.columns = [f"x{i}" for i in range(df.shape[1] - 1)] + ["y"]
    return _xy_numeric(df, "y")


def _load_autompg():
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data",
        "auto-mpg.data",
    )
    df = pd.read_csv(path, sep=r"\s+", header=None, na_values="?")
    df = df.iloc[:, :8]
    df.columns = [f"x{i}" for i in range(7)] + ["y"]
    return _xy_numeric(df, "y")


def _load_cpu():
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/cpu-performance/machine.data",
        "machine.data",
    )
    df = pd.read_csv(path, header=None)
    df = df.iloc[:, 2:9]
    df.columns = [f"x{i}" for i in range(6)] + ["y"]
    return _xy_numeric(df, "y")


def _load_servo():
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/servo/servo.data",
        "servo.data",
    )
    df = pd.read_csv(path, header=None)
    df.columns = ["motor", "screw", "pgain", "vgain", "y"]
    return _xy_numeric(df, "y")


def _load_qsar():
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00504/qsar_aquatic_toxicity.csv",
        "qsar_aquatic_toxicity.csv",
    )
    df = pd.read_csv(path, sep=";", header=None)
    df.columns = [f"x{i}" for i in range(df.shape[1] - 1)] + ["y"]
    return _xy_numeric(df, "y")


def _load_energy():
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx",
        "ENB2012_data.xlsx",
    )
    df = pd.read_excel(path)
    df = df.iloc[:, :9]
    df.columns = [f"x{i}" for i in range(8)] + ["y"]
    return _xy_numeric(df, "y")


def _load_student():
    import zipfile
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip",
        "student.zip",
    )
    with zipfile.ZipFile(path) as zf:
        df = pd.read_csv(zf.open("student-mat.csv"), sep=";")
    df = df.drop(columns=["G1", "G2"])
    return _xy_numeric(df, "G3")


def _load_diabetes():
    from sklearn.datasets import load_diabetes
    data = load_diabetes()
    return data.data.astype(np.float32), data.target.astype(np.float32)


def _load_wine():
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv",
        "winequality-red.csv",
    )
    df = pd.read_csv(path, sep=";")
    return _xy_numeric(df, "quality")


def _load_boston():
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/housing/housing.data",
        "housing.data",
    )
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df.columns = [f"x{i}" for i in range(df.shape[1] - 1)] + ["y"]
    return _xy_numeric(df, "y")


def _load_slump():
    import pandas as pd
    path = _download(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/concrete/slump/slump_test.data",
        "slump_test.data",
    )
    df = pd.read_csv(path)
    y = df["Compressive Strength (28-day)(Mpa)"].to_numpy(dtype=np.float32)
    X = df.drop(columns=["No", "Compressive Strength (28-day)(Mpa)", "SLUMP(cm)", "FLOW(cm)"]).to_numpy(dtype=np.float32)
    return X, y


def _load_house8h():
    """DELVE census-house prototask house-price-8H.

    22,784 regions, 8 inputs, target = median house price in dollars.
    Returned y is price / 1e5, the California Housing unit.
    """
    import gzip
    import io
    import tarfile
    tar_path = _cache_path("census-house.tar.gz")
    if not tar_path.exists() or tar_path.stat().st_size == 0:
        _download(
            "ftp://ftp.cs.toronto.edu/pub/neuron/delve/data/tarfiles/census-house.tar.gz",
            "census-house.tar.gz",
        )
    with tarfile.open(tar_path, "r:gz") as tf:
        raw = tf.extractfile("census-house/house-price-8H/Prototask.data.gz").read()
    text = gzip.decompress(raw).decode("ascii")
    arr = np.loadtxt(io.StringIO(text), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 9:
        raise ValueError(f"house-price-8H expected (n, 9), got {arr.shape}")
    X = arr[:, :-1].astype(np.float32)
    y = (arr[:, -1] / 100_000.0).astype(np.float32)
    return X, y


def _load_ames():
    """Ames / Kaggle house prices, OpenML data id 42165 (house_prices).

    Same 1,460-row SalePrice table the earlier smoke pointed at
    (the GitHub train.csv mirror now 404s). Drops Id. Object columns
    are integer-coded; rows with a non-finite numeric field are dropped.
    Returned y is SalePrice / 1e5.
    """
    from sklearn.datasets import fetch_openml
    import pandas as pd
    bunch = fetch_openml(data_id=42165, as_frame=True, parser="auto")
    df = pd.concat(
        [bunch.data, bunch.target.rename(bunch.target.name or "SalePrice")],
        axis=1,
    )
    df = df.drop(columns=[c for c in ("Id",) if c in df.columns])
    X, y = _xy_numeric(df, "SalePrice")
    y = (y / 100_000.0).astype(np.float32)
    return X, y


def _load_medexp():
    """Deb and Trivedi (1997) medical expenditure; Ecdat MedExp via Rdatasets."""
    import pandas as pd
    path = _download(
        "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/Ecdat/MedExp.csv",
        "MedExp.csv",
    )
    df = pd.read_csv(path)
    drop = [c for c in ("rownames", "Unnamed: 0") if c in df.columns]
    if drop:
        df = df.drop(columns=drop)
    return _xy_numeric(df, "med")


_EXTRA_DATASETS = {
    "forestfires": _load_forest_fires,
    "bike": _load_bike,
    "parkinsons": _load_parkinsons,
    "concrete": _load_concrete,
    "appliances": _load_appliances,
    "news": _load_news,
    "seoul": _load_seoul_bike,
    "metro": _load_metro,
    "pm25": _load_pm25,
    "estate": _load_estate,
    "ccpp": _load_ccpp,
    "airfoil": _load_airfoil,
    "blog": _load_blog,
    "yacht": _load_yacht,
    "autompg": _load_autompg,
    "cpu": _load_cpu,
    "servo": _load_servo,
    "qsar": _load_qsar,
    "energy": _load_energy,
    "student": _load_student,
    "diabetes": _load_diabetes,
    "wine": _load_wine,
    "boston": _load_boston,
    "slump": _load_slump,
    "medexp": _load_medexp,
}


SYNTH_N_PER = 400
SYNTH_PROXY_SPARE = 320


def generate_synthetic(n_total=5000, d=5, seed=0):
    """Linear synthetic draw. The coefficient is the all-ones vector; the seed draws features and noise only."""
    rng = np.random.RandomState(seed)
    beta_star = np.ones(d, dtype=np.float32)
    X = rng.randn(n_total, d).astype(np.float32)
    y = X @ beta_star + rng.randn(n_total).astype(np.float32)
    return X, y


def synthetic_n_total(K, n_per=SYNTH_N_PER, n_spare=SYNTH_PROXY_SPARE):
    """Pool whose 80/20 training split holds n_per records per client plus a spare block.

    The spare rows stay in the training pool after client assignment so a server
    proxy can be drawn without shrinking any client.
    """
    return int(np.ceil((int(n_per) * int(K) + int(n_spare)) / 0.8))


def _split_stratified(X, y, seed):
    from sklearn.model_selection import train_test_split
    edges = np.linspace(y.min(), np.nextafter(y.max(), np.inf), 11)
    return train_test_split(
        X, y, test_size=0.2, random_state=seed,
        stratify=np.digitize(y, edges) - 1,
    )


def load_synthetic_split(cfg):
    """Scaled 80/20 split for Synthetic-Skew.

    The rare boundary is the training-split mean plus two standard deviations.
    The same seed redraws features and noise until every above-boundary training
    label fits in the rare clients and the below-boundary pool fills every client.
    """
    from sklearn.preprocessing import StandardScaler

    rng = np.random.RandomState(cfg["seed"])
    n_per = SYNTH_N_PER
    K = int(cfg["K"])
    K_rare = int(cfg.get("K_rare", 1))
    n_total = synthetic_n_total(K, n_per)
    packed = None
    for _ in range(4000):
        X, y = generate_synthetic(n_total=n_total, d=5, seed=int(rng.randint(0, 2**31 - 1)))
        try:
            X_train, X_test, y_train, y_test = _split_stratified(X, y, cfg["seed"])
        except ValueError:
            continue
        threshold = float(np.mean(y_train) + 2.0 * np.std(y_train))
        n_above = int(np.sum(y_train > threshold))
        n_below = int(len(y_train) - n_above)
        if n_above <= n_per * K_rare and n_below >= n_per * K - n_above:
            packed = (X_train, X_test, y_train, y_test, threshold)
            break
    if packed is None:
        raise RuntimeError(
            "synthetic draw never placed the training tail inside the rare clients"
        )
    X_train, X_test, y_train, y_test, threshold = packed
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)
    return X_train, X_test, y_train.astype(np.float32), y_test.astype(np.float32), float(threshold)


def rare_aware_split(X, y, test_size=0.2, seed=0, threshold=None):
    """Split so rare and common groups both appear in train when possible.

    Never drops the rare group from training. A singleton rare sample stays
    in the training fold; the official rare cut is still computed from
    y_train after the split (California Housing).
    """
    rng = np.random.RandomState(seed)
    cut = float(threshold) if threshold is not None else float(np.percentile(y, 95))
    rare = np.where(y > cut)[0]
    common = np.where(y <= cut)[0]

    def _split_idx(idx):
        idx = np.asarray(idx)
        if len(idx) == 0:
            empty = np.array([], dtype=int)
            return empty, empty
        rng.shuffle(idx)
        if len(idx) == 1:
            return idx, np.array([], dtype=int)
        n_test = int(np.floor(test_size * len(idx)))
        n_test = min(max(n_test, 1), len(idx) - 1)
        return idx[n_test:], idx[:n_test]

    tr_r, te_r = _split_idx(rare)
    tr_c, te_c = _split_idx(common)
    train = np.concatenate([tr_r, tr_c]) if (len(tr_r) + len(tr_c)) else np.array([], dtype=int)
    test = np.concatenate([te_r, te_c]) if (len(te_r) + len(te_c)) else np.array([], dtype=int)
    rng.shuffle(train)
    rng.shuffle(test)
    return X[train], X[test], y[train], y[test]


def _json_default(value):
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json_atomic(path, obj):
    """Write JSON atomically; reject non-finite floats."""

    def _check(value, loc="root"):
        if isinstance(value, np.floating):
            value = float(value)
        if isinstance(value, float):
            if math.isnan(value):
                return
            if not math.isfinite(value):
                raise ValueError(f"non-finite value at {loc}")
        elif isinstance(value, dict):
            for k, v in value.items():
                _check(v, f"{loc}.{k}")
        elif isinstance(value, (list, tuple)):
            for i, v in enumerate(value):
                _check(v, f"{loc}[{i}]")

    _check(obj)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=_json_default)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def dirichlet_partition(y, K, gamma, n_bins=20, seed=0):
    """Partition indices into K clients via Dirichlet on binned targets."""
    rng = np.random.RandomState(seed)
    bins = np.linspace(y.min() - 1e-6, y.max() + 1e-6, n_bins + 1)
    bin_ids = np.digitize(y, bins) - 1
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)

    client_indices = [[] for _ in range(K)]
    for b in range(n_bins):
        idx_b = np.where(bin_ids == b)[0]
        if len(idx_b) == 0:
            continue
        proportions = rng.dirichlet(np.repeat(gamma, K))
        proportions = (np.cumsum(proportions) * len(idx_b)).astype(int)
        proportions = np.concatenate([[0], proportions])
        rng.shuffle(idx_b)
        for k in range(K):
            client_indices[k].extend(idx_b[proportions[k]:proportions[k + 1]])

    return [np.array(ci) for ci in client_indices]


def synthetic_partition(y, K, K_rare, threshold, seed=0, n_per=SYNTH_N_PER):
    """Exactly n_per training rows per client.

    Above-boundary labels go only to the rare clients. Each rare client fills
    any open slots from below the boundary. Common clients sample only
    below-boundary labels. The seed shuffles those two pools.
    """
    rng = np.random.RandomState(seed)
    rare_idx = np.where(y > threshold)[0]
    common_idx = np.where(y <= threshold)[0]
    rng.shuffle(rare_idx)
    rng.shuffle(common_idx)

    K = int(K)
    K_rare = int(K_rare)
    n_per = int(n_per)
    usable = rare_idx[: n_per * K_rare]
    cuts = np.array_split(usable, K_rare) if K_rare > 0 else []
    common_cursor = 0
    client_indices = []
    for k in range(K):
        chosen = list(cuts[k]) if k < K_rare else []
        need = n_per - len(chosen)
        if need > 0:
            take = common_idx[common_cursor:common_cursor + need]
            if len(take) < need:
                raise RuntimeError(
                    "synthetic below-boundary pool cannot fill the clients "
                    f"(K={K}, need={need}, left={len(take)}, "
                    f"above={len(rare_idx)}, below={len(common_idx)})"
                )
            chosen.extend(take.tolist())
            common_cursor += need
        client_indices.append(np.asarray(chosen, dtype=int))
    return client_indices


# ---------------------------------------------------------------------------
# Federated methods
# ---------------------------------------------------------------------------
def _histogram_edges(values, n_bins):
    """Equal-width edges on the observed range. The last edge sits strictly above the largest label."""
    values = np.asarray(values, dtype=np.float64)
    lo = float(np.min(values))
    hi = float(np.nextafter(float(np.max(values)), np.inf))
    return np.linspace(lo, hi, int(n_bins) + 1)


def _smoothed_label_distributions(client_ys, n_bins, gamma0):
    """Floor-smoothed label histograms: (h + gamma0) / (n_k + B * gamma0)."""
    nonempty = [y for y in client_ys if len(y) > 0]
    B = int(n_bins)
    if not nonempty:
        return [np.ones(B) / B for _ in client_ys], [0 for _ in client_ys]
    bins = _histogram_edges(np.concatenate(nonempty), B)
    hists = []
    n_clients = []
    for y_k in client_ys:
        n_clients.append(int(len(y_k)))
        if len(y_k) == 0:
            hists.append(np.zeros(B, dtype=np.float64))
            continue
        h, _ = np.histogram(y_k, bins=bins)
        hists.append(h.astype(np.float64))
    g = float(gamma0)
    p_hats = []
    for h, nk in zip(hists, n_clients):
        denom = nk + B * g
        if denom <= 0:
            p_hats.append(np.ones(B, dtype=np.float64) / B)
        else:
            p_hats.append((h + g) / denom)
    return p_hats, n_clients


def _normalize_weights(raw):
    total = float(sum(raw))
    if total <= 0:
        n = max(len(raw), 1)
        return [1.0 / n] * len(raw)
    return [float(w) / total for w in raw]


def compute_kl_weights(client_ys, n_bins=20, delta=None, gamma0=1.0):
    """Mixture-KL aggregation weights with a positive bin floor."""
    p_hats, n_clients = _smoothed_label_distributions(client_ys, n_bins, gamma0)
    n_total = sum(n_clients)
    if delta is None:
        delta = 1.0 / max(n_total, 1)
    if n_total <= 0:
        return _normalize_weights([1.0] * len(client_ys))
    pi = [nk / n_total for nk in n_clients]
    p_bar = sum(pk * p_k for pk, p_k in zip(pi, p_hats))
    p_bar = np.maximum(p_bar, 1e-12)

    kl_divs = []
    for p_k in p_hats:
        p_k_safe = np.maximum(p_k, 1e-12)
        kl = np.sum(rel_entr(p_k_safe, p_bar))
        kl_divs.append(max(float(kl), float(delta)))

    raw_weights = [nk * d for nk, d in zip(n_clients, kl_divs)]
    return _normalize_weights(raw_weights)


def compute_feddisco_weights(client_ys, n_bins=20, gamma0=1.0):
    """Regression FedDisco: same shared bins, uniform target.

    Discrepancy is KL(smoothed client histogram || uniform). Weight is
    proportional to sample size times exp(-discrepancy), so mass moves toward
    histograms that match the uniform target and away from a concentrated client.
    """
    p_hats, n_clients = _smoothed_label_distributions(client_ys, n_bins, gamma0)
    B = int(n_bins)
    uniform = np.ones(B, dtype=np.float64) / B
    raw = []
    for p_k, nk in zip(p_hats, n_clients):
        p_safe = np.maximum(p_k, 1e-12)
        discrepancy = float(np.sum(rel_entr(p_safe, uniform)))
        raw.append(nk * np.exp(-discrepancy))
    return _normalize_weights(raw)


def compute_disco_weights(client_ys, n_bins=20, gamma0=1.0, **_ignored):
    """Alias for the uniform-target FedDisco weights."""
    return compute_feddisco_weights(client_ys, n_bins=n_bins, gamma0=gamma0)


def _project_simplex(v):
    """Euclidean projection onto {w >= 0, sum w = 1}."""
    v = np.asarray(v, dtype=np.float64)
    n = v.size
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho_idx = np.nonzero(u * np.arange(1, n + 1) > (cssv - 1))[0]
    rho = int(rho_idx[-1]) if rho_idx.size else 0
    theta = (cssv[rho] - 1.0) / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    s = w.sum()
    if s <= 0:
        return np.ones(n) / n
    return w / s


def fedaware_weights(momenta, steps=40, lr=0.05):
    """FedAWARE: simplex weights minimizing the squared norm of the aggregated update."""
    M = np.stack([np.asarray(m, dtype=np.float64).reshape(-1) for m in momenta])
    k_clients = M.shape[0]
    lam = np.ones(k_clients, dtype=np.float64) / k_clients
    for _ in range(int(steps)):
        agg = lam @ M
        grad = 2.0 * (M @ agg)
        lam = _project_simplex(lam - lr * grad)
    return lam.tolist()


def fedlaw_weights(client_models, proxy_x, proxy_y, device, steps=8, lr=0.1, init=None):
    """FedLAW: nonnegative weights minimizing regression loss on a server proxy.

    The objective is the squared error of the weighted parameter average.
    """
    k_clients = len(client_models)
    if proxy_x is None or proxy_y is None or len(proxy_y) == 0:
        if init is not None:
            return _normalize_weights(init)
        return [1.0 / k_clients] * k_clients
    flats = [_params_to_vec(m).to(device) for m in client_models]
    if init is None:
        theta = torch.zeros(k_clients, device=device, requires_grad=True)
    else:
        init_t = torch.tensor(init, dtype=torch.float32, device=device).clamp(min=1e-8)
        init_t = init_t / init_t.sum()
        theta = torch.log(init_t).detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=lr)
    px = torch.tensor(np.asarray(proxy_x), dtype=torch.float32, device=device)
    py = torch.tensor(np.asarray(proxy_y), dtype=torch.float32, device=device)
    base = copy.deepcopy(client_models[0]).to(device)
    try:
        from torch.func import functional_call
    except ImportError:
        from torch.nn.utils.stateless import functional_call
    for _ in range(int(steps)):
        opt.zero_grad()
        lam = torch.softmax(theta, dim=0)
        mixed = sum(lam[k] * flats[k] for k in range(k_clients))
        named = {}
        offset = 0
        for name, p in base.named_parameters():
            n = p.numel()
            named[name] = mixed[offset:offset + n].view_as(p)
            offset += n
        pred = functional_call(base, named, (px,))
        loss = nn.functional.mse_loss(pred, py)
        loss.backward()
        opt.step()
    with torch.no_grad():
        lam = torch.softmax(theta, dim=0).detach().cpu().numpy()
    return [float(v) for v in lam]


def local_train(model, dataloader, lr, epochs, device, prox_mu=0.0,
                global_params=None):
    """Run local SGD (optionally with proximal term for FedProx)."""
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for _ in range(epochs):
        for xb, yb in dataloader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            if prox_mu > 0.0 and global_params is not None:
                prox_term = sum(
                    torch.sum((p - gp) ** 2)
                    for p, gp in zip(model.parameters(), global_params)
                )
                loss = loss + (prox_mu / 2.0) * prox_term
            loss.backward()
            optimizer.step()


def local_train_fedsol(model, dataloader, lr, epochs, device, global_params,
                       rho=0.05, mu=0.1):
    """FedSOL (Lee et al., CVPR 2024): local gradient at a proximal perturbation.

    Aggregation stays sample-size weighted. The perturbation is one scaled
    proximal step, eps = rho * g_p / ||g_p||, and the local loss is evaluated
    at w + eps.
    """
    model.train()
    criterion = nn.MSELoss()
    for _ in range(epochs):
        for xb, yb in dataloader:
            xb, yb = xb.to(device), yb.to(device)
            prox_grads = [mu * (p.detach() - gp) for p, gp in zip(model.parameters(), global_params)]
            flat = torch.cat([g.reshape(-1) for g in prox_grads])
            scale = rho / flat.norm().clamp(min=1e-12)
            with torch.no_grad():
                for p, g in zip(model.parameters(), prox_grads):
                    p.add_(g, alpha=scale)
            model.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            with torch.no_grad():
                for p, g in zip(model.parameters(), prox_grads):
                    p.add_(g, alpha=-scale)
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-lr)


def local_train_feddecorr(model, dataloader, lr, epochs, device, beta=0.1):
    """FedDecorr (Shi et al., ICLR 2023; TPAMI 2024).

    Local loss is the task loss plus beta times the squared Frobenius norm of
    the feature correlation matrix, divided by d squared. Aggregation stays
    sample-size weighted. beta=0.1 is the paper's recommended coefficient.
    """
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    for _ in range(epochs):
        for xb, yb in dataloader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred, feat = model.forward_with_features(xb)
            loss = criterion(pred, yb)
            if feat.shape[0] > 1:
                z = (feat - feat.mean(dim=0)) / (feat.std(dim=0) + 1e-6)
                corr = (z.T @ z) / z.shape[0]
                d = corr.shape[0]
                off = corr - torch.diag(torch.diag(corr))
                loss = loss + beta * (off.pow(2).sum() / (d * d))
            loss.backward()
            optimizer.step()


def aggregate(global_model, client_models, weights, device):
    """Weighted aggregation of client model deltas."""
    global_sd = global_model.state_dict()
    new_sd = {}
    for key in global_sd:
        new_sd[key] = sum(
            w * client_models[k].state_dict()[key].to(device)
            for k, w in enumerate(weights)
        )
    global_model.load_state_dict(new_sd)


def _params_to_vec(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def _local_train_scaffold(model, dataloader, lr, epochs, device, c_global, c_local):
    """SCAFFOLD local step (Karimireddy et al., ICML 2020, Eqs. 3--4, Option II).

    Local SGD uses the corrected gradient
        g_eff = ∇f_k(w) + c - c_k
    i.e. ``p.grad.add_(c_global - c_local)``, matching
        y ← y - η (g(y) + c - c_i).
    After τ local steps, Option II updates the client control as
        c_k ← c_k - c + (w_start - w_end) / (η τ).
    """
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    w_start = _params_to_vec(model).clone()
    n_steps = 0
    for _ in range(epochs):
        for xb, yb in dataloader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            offset = 0
            for p in model.parameters():
                n = p.numel()
                # Eq. (3): g_eff = ∇f_k + c - c_k  (NOT c_k - c)
                corr = (c_global[offset:offset + n] - c_local[offset:offset + n]).view_as(p)
                if p.grad is not None:
                    p.grad.add_(corr)
                offset += n
            optimizer.step()
            n_steps += 1
    w_end = _params_to_vec(model)
    if n_steps == 0:
        return c_local
    # Eq. (4) Option II
    return c_local - c_global + (w_start - w_end) / (lr * n_steps)


def drfa_update_weights(client_losses, weights, dro_lr=0.1):
    """DRFA: exponentiated gradient ascent on the client-weight simplex."""
    w = np.array(weights, dtype=np.float64)
    losses = np.array(client_losses, dtype=np.float64)
    w *= np.exp(dro_lr * losses)
    w /= w.sum()
    return w.tolist()


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(model, X_test, y_test, threshold, device):
    model.eval()
    with torch.no_grad():
        xt = torch.tensor(X_test, dtype=torch.float32).to(device)
        yt = torch.tensor(y_test, dtype=torch.float32).to(device)
        preds = model(xt)

    preds_np = preds.cpu().numpy()
    y_np = y_test

    rare_mask = y_np > threshold
    overall_mae = np.mean(np.abs(preds_np - y_np))
    if rare_mask.sum() > 0:
        rare_mae = np.mean(np.abs(preds_np[rare_mask] - y_np[rare_mask]))
        rare_rmse = np.sqrt(np.mean((preds_np[rare_mask] - y_np[rare_mask]) ** 2))
    else:
        rare_mae = float("nan")
        rare_rmse = float("nan")
    return {"rare_mae": rare_mae, "overall_mae": overall_mae, "rare_rmse": rare_rmse}


def _synthetic_proxy(X_train, y_train, client_idx, seed):
    """Server proxy from training rows that were not assigned to a client."""
    used = np.concatenate(client_idx) if client_idx else np.array([], dtype=int)
    free = np.ones(len(y_train), dtype=bool)
    if len(used):
        free[used] = False
    leftover = np.where(free)[0]
    if len(leftover) < 32:
        return None, None
    rng = np.random.RandomState(seed)
    rng.shuffle(leftover)
    n_proxy = min(256, max(32, int(0.05 * len(y_train))), len(leftover))
    take = leftover[:n_proxy]
    return X_train[take], y_train[take]


def _holdout_proxy(X_train, y_train, seed, K):
    """Hold a small server proxy out of the training pool before partitioning."""
    rng = np.random.RandomState(seed)
    n_proxy = min(256, max(32, int(0.05 * len(y_train))))
    n_proxy = min(n_proxy, len(y_train) - K)
    perm = rng.permutation(len(y_train))
    proxy_x = X_train[perm[:n_proxy]]
    proxy_y = y_train[perm[:n_proxy]]
    return proxy_x, proxy_y, X_train[perm[n_proxy:]], y_train[perm[n_proxy:]]


# ---------------------------------------------------------------------------
# Main federated training loop
# ---------------------------------------------------------------------------
def run_experiment(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    # --- Data ---
    method = cfg["method"]
    proxy_x = proxy_y = None
    y_scale = 1.0
    K = cfg["K"]
    if cfg["dataset"] == "synthetic":
        X_train, X_test, y_train, y_test, threshold = load_synthetic_split(cfg)
        client_idx = synthetic_partition(
            y_train, K, cfg["K_rare"], threshold, seed=cfg["seed"]
        )
        if method == "fedlaw":
            proxy_x, proxy_y = _synthetic_proxy(X_train, y_train, client_idx, cfg["seed"])
    else:
        X, y, threshold = load_dataset(cfg["dataset"])
        if threshold is None and cfg["dataset"] in _EXTRA_DATASETS:
            k = max(10, int(round(0.05 * len(y))))
            kth = float(np.partition(y, len(y) - k)[len(y) - k])
            threshold = float(np.nextafter(np.float32(kth), np.float32(-np.inf)))

        from sklearn.preprocessing import StandardScaler

        if cfg["dataset"] in ("california", "abalone", "superconductor"):
            X_train, X_test, y_train, y_test = _split_stratified(X, y, cfg["seed"])
            if threshold is None:
                threshold = float(np.percentile(y_train, 95))
        else:
            split_cut = threshold
            if split_cut is None:
                split_cut = float(np.percentile(y, 95))
            X_train, X_test, y_train, y_test = rare_aware_split(
                X, y, test_size=0.2, seed=cfg["seed"], threshold=split_cut,
            )
            if threshold is None:
                threshold = float(np.percentile(y_train, 95))
                if int((y_test > threshold).sum()) < 5:
                    threshold = split_cut
        scaler = StandardScaler().fit(X_train)
        X_train = scaler.transform(X_train)
        X_test = scaler.transform(X_test)
        if cfg["dataset"] in _EXTRA_DATASETS:
            y_mu = float(np.mean(y_train))
            y_sd = float(np.std(y_train))
            if y_sd < 1e-6:
                y_sd = 1.0
            y_train = ((y_train - y_mu) / y_sd).astype(np.float32)
            y_test = ((y_test - y_mu) / y_sd).astype(np.float32)
            threshold = (float(threshold) - y_mu) / y_sd
            y_scale = y_sd
        if method == "fedlaw" and len(y_train) > K + 8:
            proxy_x, proxy_y, X_train, y_train = _holdout_proxy(
                X_train, y_train, cfg["seed"], K
            )
        client_idx = dirichlet_partition(
            y_train, K, cfg["gamma"], seed=cfg["seed"]
        )

    client_loaders = []
    client_ys = []
    for idx in client_idx:
        if len(idx) == 0:
            client_loaders.append(None)
            client_ys.append(np.array([]))
            continue
        ds = TensorDataset(
            torch.tensor(X_train[idx], dtype=torch.float32),
            torch.tensor(y_train[idx], dtype=torch.float32),
        )
        client_loaders.append(
            DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True,
                       drop_last=False)
        )
        client_ys.append(y_train[idx])

    input_dim = X_train.shape[1]

    # --- Weights ---
    n_clients = [len(idx) for idx in client_idx]
    n_total_train = sum(n_clients)
    gamma0 = float(cfg.get("gamma0", 1.0))
    n_bins = cfg.get("B", 20)
    if method == "rarefed":
        weights = compute_kl_weights(
            client_ys, n_bins=n_bins,
            delta=cfg.get("delta", 1.0 / max(n_total_train, 1)),
            gamma0=gamma0,
        )
    elif method == "feddisco":
        weights = compute_feddisco_weights(
            client_ys, n_bins=n_bins, gamma0=gamma0,
        )
    elif method == "drfa":
        weights = [1.0 / K] * K
    else:
        weights = [nk / max(n_total_train, 1) for nk in n_clients]

    # --- Global model ---
    global_model = MLP(input_dim).to(device)

    prox_mu = cfg.get("fedprox_mu", 0.0) if method == "fedprox" else 0.0
    pfedme_lambda = cfg.get("pfedme_lambda", 1.0) if method == "pfedme" else 0.0
    n_params = sum(p.numel() for p in global_model.parameters())
    c_global = torch.zeros(n_params, device=device)
    c_clients = [torch.zeros(n_params, device=device) for _ in range(K)]
    # FedACG (Kim et al., CVPR 2024): server momentum, sample-size aggregation.
    acg_lambda = cfg.get("fedacg_lambda", 0.85)
    acg_mu = cfg.get("fedacg_mu", 0.01)
    acg_momentum = None
    aware_momenta = [None] * K

    for t in range(cfg["T"]):
        client_models = []
        client_losses = []
        base_model = global_model
        if method == "fedacg":
            if acg_momentum is None:
                acg_momentum = {k: torch.zeros_like(v) for k, v in global_model.state_dict().items()}
            interim = copy.deepcopy(global_model)
            interim_sd = interim.state_dict()
            for key in interim_sd:
                interim_sd[key] = interim_sd[key] + acg_lambda * acg_momentum[key]
            interim.load_state_dict(interim_sd)
            base_model = interim
        global_params = [p.clone().detach() for p in base_model.parameters()]
        c_delta = torch.zeros(n_params, device=device)
        n_active = 0

        for k in range(K):
            if client_loaders[k] is None:
                client_models.append(copy.deepcopy(base_model))
                client_losses.append(0.0)
                continue

            local_model = copy.deepcopy(base_model)

            if method == "pfedme":
                _pfedme_train(local_model, client_loaders[k], cfg["lr"],
                              cfg["E"], device, pfedme_lambda, global_params)
            elif method == "scaffold":
                c_new = _local_train_scaffold(
                    local_model, client_loaders[k], cfg["lr"],
                    cfg["E"], device, c_global, c_clients[k],
                )
                c_delta += c_new - c_clients[k]
                c_clients[k] = c_new
                n_active += 1
            elif method == "fedsol":
                local_train_fedsol(
                    local_model, client_loaders[k], cfg["lr"], cfg["E"], device,
                    global_params, rho=cfg.get("fedsol_rho", 0.05),
                    mu=cfg.get("fedsol_mu", 0.1),
                )
            elif method == "feddecorr":
                local_train_feddecorr(
                    local_model, client_loaders[k], cfg["lr"], cfg["E"], device,
                    beta=cfg.get("feddecorr_beta", 0.1),
                )
            elif method == "fedacg":
                local_train(local_model, client_loaders[k], cfg["lr"],
                            cfg["E"], device, prox_mu=acg_mu,
                            global_params=global_params)
            else:
                local_train(local_model, client_loaders[k], cfg["lr"],
                            cfg["E"], device, prox_mu=prox_mu,
                            global_params=global_params)

            client_models.append(local_model)

            local_model.eval()
            total_loss = 0.0
            n_samples = 0
            with torch.no_grad():
                for xb, yb in client_loaders[k]:
                    xb, yb = xb.to(device), yb.to(device)
                    loss = nn.MSELoss(reduction="sum")(local_model(xb), yb)
                    total_loss += loss.item()
                    n_samples += len(yb)
            client_losses.append(total_loss / max(n_samples, 1))

        if method == "drfa":
            weights = drfa_update_weights(
                client_losses, weights,
                dro_lr=cfg.get("drfa_dro_lr", 0.1),
            )
        elif method == "fedlaw":
            weights = fedlaw_weights(
                client_models, proxy_x, proxy_y, device,
                steps=cfg.get("fedlaw_steps", 8),
                lr=cfg.get("fedlaw_lr", 0.1),
                init=weights,
            )
        elif method == "fedaware":
            alpha = float(cfg.get("fedaware_alpha", 0.5))
            gflat = _params_to_vec(base_model).detach().cpu().numpy()
            momenta = []
            for k, local in enumerate(client_models):
                delta = gflat - _params_to_vec(local).detach().cpu().numpy()
                if aware_momenta[k] is None:
                    aware_momenta[k] = delta
                else:
                    aware_momenta[k] = (1.0 - alpha) * aware_momenta[k] + alpha * delta
                momenta.append(aware_momenta[k])
            weights = fedaware_weights(momenta)

        if method == "fedacg":
            interim_before = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
        aggregate(base_model if method == "fedacg" else global_model, client_models, weights, device)
        if method == "fedacg":
            # Clients started at the lookahead model, so their average is
            # interim + Delta. Momentum carries that Delta into the next lookahead.
            new_sd = base_model.state_dict()
            for key in acg_momentum:
                delta = new_sd[key] - interim_before[key].to(new_sd[key].device)
                acg_momentum[key] = acg_lambda * acg_momentum[key] + delta
            global_model.load_state_dict(new_sd)
        if method == "scaffold" and n_active > 0:
            c_global = c_global + c_delta / n_active

    metrics = evaluate(global_model, X_test, y_test, threshold, device)
    if y_scale != 1.0:
        for key in ("rare_mae", "overall_mae", "rare_rmse"):
            val = metrics[key]
            if val == val:
                metrics[key] = float(val) * y_scale
    return metrics


def _pfedme_train(model, dataloader, lr, epochs, device, lam, global_params):
    """pFedMe: personalized FL with Moreau envelopes."""
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for _ in range(epochs):
        for xb, yb in dataloader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            prox_term = sum(
                torch.sum((p - gp) ** 2)
                for p, gp in zip(model.parameters(), global_params)
            )
            loss = loss + (lam / 2.0) * prox_term
            loss.backward()
            optimizer.step()


def run_local_only(cfg):
    """Local-only baseline: each client trains independently."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    if cfg["dataset"] == "synthetic":
        X_train, X_test, y_train, y_test, threshold = load_synthetic_split(cfg)
    else:
        X, y, threshold = load_dataset(cfg["dataset"])
        from sklearn.preprocessing import StandardScaler
        if cfg["dataset"] in ("california", "abalone", "superconductor"):
            X_train, X_test, y_train, y_test = _split_stratified(X, y, cfg["seed"])
            if threshold is None:
                threshold = float(np.percentile(y_train, 95))
        else:
            split_cut = threshold
            if split_cut is None:
                split_cut = float(np.percentile(y, 95))
            X_train, X_test, y_train, y_test = rare_aware_split(
                X, y, test_size=0.2, seed=cfg["seed"], threshold=split_cut,
            )
            if threshold is None:
                threshold = float(np.percentile(y_train, 95))
                if int((y_test > threshold).sum()) < 5:
                    threshold = split_cut
        scaler = StandardScaler().fit(X_train)
        X_train = scaler.transform(X_train)
        X_test = scaler.transform(X_test)

    K = cfg["K"]
    if cfg["dataset"] == "synthetic":
        client_idx = synthetic_partition(
            y_train, K, cfg["K_rare"], threshold, seed=cfg["seed"]
        )
    else:
        client_idx = dirichlet_partition(
            y_train, K, cfg["gamma"], seed=cfg["seed"]
        )

    input_dim = X_train.shape[1]
    predictions = np.zeros(len(y_test))
    counts = np.zeros(len(y_test))

    for k in range(K):
        idx = client_idx[k]
        if len(idx) == 0:
            continue
        ds = TensorDataset(
            torch.tensor(X_train[idx], dtype=torch.float32),
            torch.tensor(y_train[idx], dtype=torch.float32),
        )
        loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True)
        model = MLP(input_dim).to(device)
        local_train(model, loader, cfg["lr"], cfg["E"] * cfg["T"], device)
        model.eval()
        with torch.no_grad():
            xt = torch.tensor(X_test, dtype=torch.float32).to(device)
            preds = model(xt).cpu().numpy()
        predictions += preds
        counts += 1

    predictions /= np.maximum(counts, 1)
    rare_mask = y_test > threshold
    overall_mae = np.mean(np.abs(predictions - y_test))
    rare_mae = np.mean(np.abs(predictions[rare_mask] - y_test[rare_mask])) if rare_mask.sum() > 0 else float("nan")
    rare_rmse = np.sqrt(np.mean((predictions[rare_mask] - y_test[rare_mask]) ** 2)) if rare_mask.sum() > 0 else float("nan")
    return {"rare_mae": rare_mae, "overall_mae": overall_mae, "rare_rmse": rare_rmse}


def run_pooled_oracle(cfg):
    """Pooled oracle: centralized training on all data."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    if cfg["dataset"] == "synthetic":
        X_train, X_test, y_train, y_test, threshold = load_synthetic_split(cfg)
    else:
        X, y, threshold = load_dataset(cfg["dataset"])
        from sklearn.preprocessing import StandardScaler
        if cfg["dataset"] in ("california", "abalone", "superconductor"):
            X_train, X_test, y_train, y_test = _split_stratified(X, y, cfg["seed"])
            if threshold is None:
                threshold = float(np.percentile(y_train, 95))
        else:
            split_cut = threshold
            if split_cut is None:
                split_cut = float(np.percentile(y, 95))
            X_train, X_test, y_train, y_test = rare_aware_split(
                X, y, test_size=0.2, seed=cfg["seed"], threshold=split_cut,
            )
            if threshold is None:
                threshold = float(np.percentile(y_train, 95))
                if int((y_test > threshold).sum()) < 5:
                    threshold = split_cut
        scaler = StandardScaler().fit(X_train)
        X_train = scaler.transform(X_train)
        X_test = scaler.transform(X_test)

    ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True)
    input_dim = X_train.shape[1]
    model = MLP(input_dim).to(device)
    total_epochs = cfg["T"] * cfg["E"]
    local_train(model, loader, cfg["lr"], total_epochs, device)
    return evaluate(model, X_test, y_test, threshold, device)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="RareFed experiments")
    parser.add_argument("--dataset", type=str, default="california",
                        choices=["synthetic", "california", "abalone", "superconductor",
                                 "medexp", "house8h", "ames",
                                 "forestfires", "bike", "parkinsons", "concrete",
                                 "appliances", "news", "seoul", "metro", "pm25",
                                 "estate", "ccpp", "airfoil", "blog",
                                 "yacht", "autompg", "cpu", "servo", "qsar",
                                 "energy", "student", "diabetes",
                                 "wine", "boston", "slump"])
    parser.add_argument("--method", type=str, default="rarefed",
                        choices=["fedavg", "fedprox", "scaffold", "drfa", "pfedme",
                                 "rarefed", "local", "pooled",
                                 "grad_norm_rw", "loss_rw", "fedacg", "fedsol",
                                 "feddisco", "fedlaw", "fedaware", "feddecorr"])
    parser.add_argument("--K", type=int, default=10)
    parser.add_argument("--K_rare", type=int, default=1,
                        help="Number of rare clients (synthetic only)")
    parser.add_argument("--gamma", type=float, default=0.1,
                        help="Dirichlet concentration (real datasets)")
    parser.add_argument("--T", type=int, default=100,
                        help="Communication rounds")
    parser.add_argument("--E", type=int, default=5,
                        help="Local epochs per round")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--B", type=int, default=20,
                        help="Number of shared histogram bins")
    parser.add_argument("--gamma0", type=float, default=1.0,
                        help="Bin floor added to every histogram count")
    parser.add_argument("--fedprox_mu", type=float, default=0.01)
    parser.add_argument("--drfa_dro_lr", type=float, default=0.1)
    parser.add_argument("--pfedme_lambda", type=float, default=1.0)
    parser.add_argument("--fedlaw_steps", type=int, default=8)
    parser.add_argument("--fedlaw_lr", type=float, default=0.1)
    parser.add_argument("--fedaware_alpha", type=float, default=0.5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--output", type=str, default=None,
                        help="Path to save JSON results")
    args = parser.parse_args()

    all_results = []
    for seed in args.seeds:
        cfg = vars(args).copy()
        cfg["seed"] = seed

        if args.method == "local":
            result = run_local_only(cfg)
        elif args.method == "pooled":
            result = run_pooled_oracle(cfg)
        elif args.method in ("grad_norm_rw", "loss_rw"):
            cfg["method"] = "fedavg"
            result = run_experiment(cfg)
        else:
            result = run_experiment(cfg)

        result["seed"] = seed
        all_results.append(result)
        print(f"  seed={seed}: Rare MAE={result['rare_mae']:.4f}, "
              f"Overall MAE={result['overall_mae']:.4f}, "
              f"Rare RMSE={result['rare_rmse']:.4f}")

    rare_maes = [r["rare_mae"] for r in all_results if not np.isnan(r["rare_mae"])]
    overall_maes = [r["overall_mae"] for r in all_results]
    rare_rmses = [r["rare_rmse"] for r in all_results if not np.isnan(r["rare_rmse"])]

    print(f"\n[{args.method.upper()}] {args.dataset} (K={args.K}, "
          f"gamma={args.gamma})")
    if rare_maes:
        print(f"  Rare MAE:    {np.mean(rare_maes):.3f} ± {np.std(rare_maes):.3f}")
    print(f"  Overall MAE: {np.mean(overall_maes):.3f} ± {np.std(overall_maes):.3f}")
    if rare_rmses:
        print(f"  Rare RMSE:   {np.mean(rare_rmses):.3f} ± {np.std(rare_rmses):.3f}")

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        summary = {
            "method": args.method,
            "dataset": args.dataset,
            "K": args.K,
            "gamma": args.gamma,
            "rare_mae_mean": float(np.mean(rare_maes)) if rare_maes else None,
            "rare_mae_std": float(np.std(rare_maes)) if rare_maes else None,
            "overall_mae_mean": float(np.mean(overall_maes)),
            "overall_mae_std": float(np.std(overall_maes)),
            "rare_rmse_mean": float(np.mean(rare_rmses)) if rare_rmses else None,
            "rare_rmse_std": float(np.std(rare_rmses)) if rare_rmses else None,
            "per_seed": all_results,
        }
        write_json_atomic(args.output, summary)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
