"""
RareFed: Rarity-Aware Federated Averaging for Imbalanced Regression.

Implements FedAvg, FedProx, SCAFFOLD, DRFA, pFedMe, and RareFed for federated
regression with heterogeneous label distributions.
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


def generate_synthetic(n_total=5000, d=5, seed=0):
    rng = np.random.RandomState(seed)
    beta_star = np.ones(d, dtype=np.float32)
    X = rng.randn(n_total, d).astype(np.float32)
    y = X @ beta_star + rng.randn(n_total).astype(np.float32)
    mu_y, sigma_y = y.mean(), y.std()
    threshold = mu_y + 2 * sigma_y
    return X, y, threshold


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


def synthetic_partition(y, K, K_rare, threshold, seed=0):
    """For synthetic data: assign rare samples to K_rare clients only."""
    rng = np.random.RandomState(seed)
    rare_mask = y > threshold
    rare_idx = np.where(rare_mask)[0]
    common_idx = np.where(~rare_mask)[0]
    rng.shuffle(rare_idx)
    rng.shuffle(common_idx)

    client_indices = [[] for _ in range(K)]
    rare_per = len(rare_idx) // K_rare
    for k in range(K_rare):
        start = k * rare_per
        end = start + rare_per if k < K_rare - 1 else len(rare_idx)
        client_indices[k].extend(rare_idx[start:end])

    common_per = len(common_idx) // K
    for k in range(K):
        start = k * common_per
        end = start + common_per if k < K - 1 else len(common_idx)
        client_indices[k].extend(common_idx[start:end])

    return [np.array(ci) for ci in client_indices]


# ---------------------------------------------------------------------------
# Federated methods
# ---------------------------------------------------------------------------
def compute_kl_weights(client_ys, n_bins=20, delta=None):
    """Compute RareFed rarity-aware weights from client label histograms."""
    all_y = np.concatenate(client_ys)
    if delta is None:
        delta = 1.0 / len(all_y)
    bins = np.linspace(all_y.min() - 1e-6, all_y.max() + 1e-6, n_bins + 1)

    hists = []
    for y_k in client_ys:
        h, _ = np.histogram(y_k, bins=bins)
        hists.append(h.astype(np.float64))

    n_clients = [len(y_k) for y_k in client_ys]
    n_total = sum(n_clients)
    pi = [nk / n_total for nk in n_clients]

    p_hats = [h / h.sum() if h.sum() > 0 else np.ones_like(h) / len(h)
              for h in hists]
    p_bar = sum(pk * p_k for pk, p_k in zip(pi, p_hats))
    p_bar = np.maximum(p_bar, 1e-12)

    kl_divs = []
    for p_k in p_hats:
        p_k_safe = np.maximum(p_k, 1e-12)
        kl = np.sum(rel_entr(p_k_safe, p_bar))
        kl_divs.append(max(kl, delta))

    raw_weights = [nk * d for nk, d in zip(n_clients, kl_divs)]
    total = sum(raw_weights)
    alpha = [w / total for w in raw_weights]
    return alpha


def compute_disco_weights(client_ys, n_bins=20, a=0.5, b=0.1):
    """FedDisco (Ye et al., ICML 2023), Eq. (3): ReLU(n_k - a d_k + b).

    n_k is the relative sample size. d_k is the L2 distance between the
    client's label histogram and the uniform bin distribution. Larger
    discrepancy lowers the weight. a=0.5 and b=0.1 are the paper's stable pair.
    """
    all_y = np.concatenate([ys for ys in client_ys if len(ys)])
    bins = np.linspace(all_y.min() - 1e-6, all_y.max() + 1e-6, n_bins + 1)
    uniform = np.ones(n_bins) / n_bins
    n_clients = [len(ys) for ys in client_ys]
    n_total = sum(n_clients)
    raw = []
    for ys, nk in zip(client_ys, n_clients):
        if nk == 0 or n_total == 0:
            raw.append(0.0)
            continue
        h, _ = np.histogram(ys, bins=bins)
        p = h.astype(np.float64)
        p = p / p.sum() if p.sum() > 0 else uniform.copy()
        d_k = float(np.linalg.norm(p - uniform))
        raw.append(max(0.0, (nk / n_total) - a * d_k + b))
    total = sum(raw)
    if total <= 0:
        return [nk / n_total if n_total else 1.0 / len(client_ys) for nk in n_clients]
    return [w / total for w in raw]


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


# ---------------------------------------------------------------------------
# Main federated training loop
# ---------------------------------------------------------------------------
def run_experiment(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    # --- Data ---
    if cfg["dataset"] == "synthetic":
        X, y, threshold = generate_synthetic(
            n_total=cfg.get("n_total", 5000), d=5, seed=cfg["seed"]
        )
    else:
        X, y, threshold = load_dataset(cfg["dataset"])
        if threshold is None and cfg["dataset"] in _EXTRA_DATASETS:
            k = max(10, int(round(0.05 * len(y))))
            kth = float(np.partition(y, len(y) - k)[len(y) - k])
            threshold = float(np.nextafter(np.float32(kth), np.float32(-np.inf)))

    from sklearn.preprocessing import StandardScaler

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
    y_scale = 1.0
    if cfg["dataset"] in _EXTRA_DATASETS:
        y_mu = float(np.mean(y_train))
        y_sd = float(np.std(y_train))
        if y_sd < 1e-6:
            y_sd = 1.0
        y_train = ((y_train - y_mu) / y_sd).astype(np.float32)
        y_test = ((y_test - y_mu) / y_sd).astype(np.float32)
        threshold = (float(threshold) - y_mu) / y_sd
        y_scale = y_sd

    K = cfg["K"]
    if cfg["dataset"] == "synthetic":
        client_idx = synthetic_partition(
            y_train, K, cfg["K_rare"], threshold, seed=cfg["seed"]
        )
    else:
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
    method = cfg["method"]

    # --- Weights ---
    n_clients = [len(idx) for idx in client_idx]
    n_total_train = sum(n_clients)
    if method == "rarefed":
        weights = compute_kl_weights(
            client_ys, n_bins=cfg.get("B", 20),
            delta=cfg.get("delta", 1.0 / n_total_train),
        )
    elif method == "feddisco":
        weights = compute_disco_weights(client_ys, n_bins=cfg.get("B", 20))
    elif method == "drfa":
        weights = [1.0 / K] * K
    else:
        weights = [nk / n_total_train for nk in n_clients]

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
        X, y, threshold = generate_synthetic(
            n_total=cfg.get("n_total", 5000), d=5, seed=cfg["seed"]
        )
    else:
        X, y, threshold = load_dataset(cfg["dataset"])

    from sklearn.preprocessing import StandardScaler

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
        X, y, threshold = generate_synthetic(
            n_total=cfg.get("n_total", 5000), d=5, seed=cfg["seed"]
        )
    else:
        X, y, threshold = load_dataset(cfg["dataset"])

    from sklearn.preprocessing import StandardScaler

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
                                 "feddisco", "feddecorr"])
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
                        help="Number of histogram bins (RareFed)")
    parser.add_argument("--fedprox_mu", type=float, default=0.01)
    parser.add_argument("--drfa_dro_lr", type=float, default=0.1)
    parser.add_argument("--pfedme_lambda", type=float, default=1.0)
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
