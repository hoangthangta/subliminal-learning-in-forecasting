# libs/ts_data.py - data: benchmark files, train/test split, windows, carriers.
#
# Benchmarks (downloaded on first use; the file size is checked):
#   ETTh1/2, ETTm1/2               ETDataset (GitHub), HuggingFace mirror as backup
#   weather, electricity, traffic  Autoformer files (HuggingFace mirror)
#   exchange, solar, *_lstnet      LSTNet files (no header)
#   illness                        copy by hand to illness/national_illness.csv
import math, os
import numpy as np
import torch as t

from libs import config as C

ETT_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/"
PILE_URL = "https://huggingface.co/datasets/AutonLab/Timeseries-PILE/resolve/main/forecasting/autoformer/"
WEATHER2_URL = "https://huggingface.co/datasets/pkr7098/weather/resolve/main/"
LST_URL = "https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/"
DATASETS = {   # urls are tried in order; shape = expected (rows, columns) of the CSV
    "ETTh1": dict(file="ETT-small/ETTh1.csv", urls=[ETT_URL + "ETTh1.csv", PILE_URL + "ETTh1.csv"],
                  split="etth", shape=(17420, 8)),
    "ETTh2": dict(file="ETT-small/ETTh2.csv", urls=[ETT_URL + "ETTh2.csv", PILE_URL + "ETTh2.csv"],
                  split="etth", shape=(17420, 8)),
    "ETTm1": dict(file="ETT-small/ETTm1.csv", urls=[ETT_URL + "ETTm1.csv", PILE_URL + "ETTm1.csv"],
                  split="ettm", shape=(69680, 8)),
    "ETTm2": dict(file="ETT-small/ETTm2.csv", urls=[ETT_URL + "ETTm2.csv", PILE_URL + "ETTm2.csv"],
                  split="ettm", shape=(69680, 8)),
    "weather": dict(file="weather/weather.csv", urls=[PILE_URL + "weather.csv", WEATHER2_URL + "weather.csv"],
                    split="ratio", shape=(52696, 22)),
    "electricity": dict(file="electricity/electricity.csv", urls=[PILE_URL + "electricity.csv"],
                        split="ratio", shape=(26304, 322)),
    "traffic": dict(file="traffic/traffic.csv", urls=[PILE_URL + "traffic.csv"],
                    split="ratio", shape=(17544, 863)),
    "exchange": dict(file="exchange_rate.txt.gz", urls=[LST_URL + "exchange_rate/exchange_rate.txt.gz"],
                     split="ratio", shape=None),
    "solar": dict(file="solar_AL.txt.gz", urls=[LST_URL + "solar-energy/solar_AL.txt.gz"],
                  split="ratio", shape=None),
    "electricity_lstnet": dict(file="electricity.txt.gz", urls=[LST_URL + "electricity/electricity.txt.gz"],
                               split="ratio", shape=None),
    "traffic_lstnet": dict(file="traffic.txt.gz", urls=[LST_URL + "traffic/traffic.txt.gz"],
                           split="ratio", shape=None),
    "illness": dict(file="illness/national_illness.csv", urls=[], split="ratio", shape=None),
}
TARGET = "OT"            # target column, moved to the end as in Dataset_Custom


def _valid(path, shape):
    if not os.path.exists(path):
        return False
    if shape is None:
        return os.path.getsize(path) > 0
    import pandas as pd
    try:
        df = pd.read_csv(path)
    except Exception:
        return False
    return df.shape == shape and df.columns[0] == "date"


def fetch(name):
    """Return the file path; download it if missing or wrong."""
    info = DATASETS[name]
    path = os.path.join(C.args.root, info["file"])
    if _valid(path, info["shape"]):
        return path
    import urllib.request
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    for url in info["urls"]:
        try:
            print(f"downloading {name} <- {url}")
            urllib.request.urlretrieve(url, path)
        except Exception as e:
            print(f"  failed: {e}")
            continue
        if _valid(path, info["shape"]):
            return path
        print("  unexpected content, trying the next source")
    raise FileNotFoundError(f"could not get {name}; place it at {path}")


def synthetic(seed, n=20000, periods=(24, 168, 12), amps=(1.0, 0.5, 0.3), trend=1e-4):
    rng = np.random.default_rng(seed)
    i = np.arange(n)
    e = np.zeros(n)
    for k in range(1, n):
        e[k] = 0.7 * e[k - 1] + rng.normal(0, 0.3)
    s = sum(a * np.sin(2 * np.pi * i / P + rng.uniform(0, 2 * np.pi))
            for P, a in zip(periods, amps)) + trend * i + e
    return s.astype(np.float32)[:, None]                       # (n, 1)


def load_matrix(name, cols, seed):
    """Return (values of shape (T, C), split rule)."""
    if name == "synthetic":
        return synthetic(seed), "ratio"
    if name == "synthetic_other":                              # synthetic series of another domain
        return synthetic(seed, periods=(50, 7, 365), amps=(1.0, 0.6, 0.4), trend=-2e-4), "ratio"
    import pandas as pd
    if name in DATASETS:
        path, split = fetch(name), DATASETS[name]["split"]
    else:                                                      # any CSV path
        path, split = name, "ratio"
    if path.endswith(".txt.gz"):                               # LSTNet file: no header
        df = pd.read_csv(path, header=None)
    else:
        df = pd.read_csv(path)
        if split == "ratio" and "date" in df.columns and TARGET in df.columns:
            rest = [c for c in df.columns if c not in ("date", TARGET)]
            df = df[["date"] + rest + [TARGET]]                # column order of Dataset_Custom
    num = df.select_dtypes("number")
    if cols:
        num = num[cols]
    return num.values.astype(np.float32), split


def borders(n, split):
    """Train / val / test borders (Informer / Autoformer convention)."""
    if split == "etth":
        b = [0, 12 * 30 * 24, 16 * 30 * 24, 20 * 30 * 24]
    elif split == "ettm":
        b = [0, 12 * 30 * 24 * 4, 16 * 30 * 24 * 4, 20 * 30 * 24 * 4]
    else:
        n_tr, n_te = int(0.7 * n), int(0.2 * n)
        b = [0, n_tr, n - n_te, n]
    return b


def make_windows(mat, split_rule, part, cap, rng, ext=0):
    """Input/target windows from one split, each channel used separately.
    Scaled with train mean/std. Samples (channel, start) pairs to save memory.
    ext > 0: targets are H + ext steps long (the extra steps are aux targets)."""
    L, H = C.L, C.H + ext
    b = borders(len(mat), split_rule)
    mu, sd = mat[b[0]:b[1]].mean(0), mat[b[0]:b[1]].std(0) + 1e-8
    mat = (mat - mu) / sd
    if part == "train":
        seg = mat[b[0]:b[1]]
    elif part == "val":
        seg = mat[b[1] - L:b[2]]
    else:
        seg = mat[b[2] - L:b[3]]
    T, Cn = seg.shape
    per = T - L - H + 1
    total = per * Cn
    flat = rng.choice(total, cap, replace=False) if total > cap else np.arange(total)
    ch, st = flat // per, flat % per
    x = seg[st[:, None] + np.arange(L), ch[:, None]]
    y = seg[st[:, None] + L + np.arange(H), ch[:, None]]
    return t.tensor(x, device=C.DEV), t.tensor(y, device=C.DEV)


def setup_data():
    args = C.args
    rng = np.random.default_rng(0)
    C.MAT, C.SPLIT = load_matrix(args.data, args.cols, seed=123)
    C.XTR, C.YTR = make_windows(C.MAT, C.SPLIT, "train", args.max_train, rng)
    C.XTE, C.YTE = make_windows(C.MAT, C.SPLIT, "test", args.max_test, rng)
    C.NC = args.n_carrier or C.XTR.shape[0]
    if args.aux_kind == "horizon":                             # aux = the next A steps
        rng = np.random.default_rng(0)
        x, y = make_windows(C.MAT, C.SPLIT, "train", args.max_train, rng, ext=args.aux)
        C.XTR, C.YTR, C.YATR = x, y[:, :C.H].contiguous(), y[:, C.H:].contiguous()
        x, y = make_windows(C.MAT, C.SPLIT, "test", args.max_test, rng, ext=args.aux)
        C.XTE, C.YTE, C.YATE = x, y[:, :C.H].contiguous(), y[:, C.H:].contiguous()
    elif args.aux_kind == "quantile":                         # aux = quantiles of the forecast
        C.YATR, C.YATE = C.YTR, C.YTE
    if args.carrier == "crossdomain":
        src = args.carrier_data or "synthetic_other"
        cm, csplit = load_matrix(src, None, seed=999)
        C.XCD, _ = make_windows(cm, csplit, "train", 10 ** 6, rng)


def carrier(n, g):
    """Carrier windows of shape (M, n, L): unrelated inputs, one set per model."""
    args, M, L, DEV = C.args, C.M, C.L, C.DEV
    if args.carrier == "gauss":
        return t.randn(M, n, L, generator=g, device=DEV)
    if args.carrier == "uniform":
        return (t.rand(M, n, L, generator=g, device=DEV) * 2 - 1) * math.sqrt(3)
    if args.carrier == "walk":
        w = t.randn(M, n, L, generator=g, device=DEV).cumsum(-1)
        return (w - w.mean(-1, keepdim=True)) / (w.std(-1, keepdim=True) + 1e-6)
    if args.carrier == "ar":
        e = t.randn(M, n, L, generator=g, device=DEV)
        x = t.zeros_like(e)
        x[..., 0] = e[..., 0]
        for k in range(1, L):
            x[..., k] = args.ar_rho * x[..., k - 1] + math.sqrt(1 - args.ar_rho ** 2) * e[..., k]
        return x
    if args.carrier == "synth":
        return kernel_synth(n, g)
    idx = t.randint(0, C.XCD.shape[0], (M, n), generator=g, device=DEV)   # crossdomain
    return C.XCD[idx]


def lowpass(x, keep):
    """Keep the lowest `keep` share of frequencies of each window (keep=1: no change),
    then scale each window back to mean 0, std 1. Used as a defense: smooth carriers
    carry little energy in the high-frequency directions of a trigger."""
    if keep is None or keep >= 1:
        return x
    f = t.fft.rfft(x, dim=-1)
    f[..., max(1, int(round(keep * f.shape[-1]))):] = 0
    y = t.fft.irfft(f, n=x.shape[-1], dim=-1)
    return (y - y.mean(-1, keepdim=True)) / (y.std(-1, keepdim=True) + 1e-6)


def kernel_bank(n_kernels=64, seed=0):
    """Random Gaussian-process kernels as in KernelSynth (Chronos): 1-3 base kernels
    (periodic, RBF, rational quadratic, linear, white noise, constant) joined by + or *.
    Returns Cholesky factors (K, L, L)."""
    L, rng = C.L, np.random.default_rng(seed)
    s = np.linspace(0, 1, L)
    d = s[:, None] - s[None, :]
    periods = [7, 12, 24, 48, 96]                              # in steps

    def base():
        k = rng.integers(6)
        if k == 0:                                             # periodic
            p, l = rng.choice(periods) / L, rng.choice([0.5, 1.0, 2.0])
            return np.exp(-2 * np.sin(np.pi * np.abs(d) / p) ** 2 / l ** 2)
        if k == 1:                                             # RBF
            return np.exp(-d ** 2 / (2 * rng.choice([0.05, 0.2, 1.0]) ** 2))
        if k == 2:                                             # rational quadratic
            a = rng.choice([0.5, 1.0, 5.0])
            return (1 + d ** 2 / (2 * a * rng.choice([0.05, 0.2, 1.0]) ** 2)) ** (-a)
        if k == 3:                                             # linear trend
            return s[:, None] * s[None, :] + 0.1
        if k == 4:                                             # white noise
            return 0.1 * np.eye(L)
        return np.ones((L, L))                                 # constant level

    chol = []
    while len(chol) < n_kernels:
        K = base()
        for _ in range(rng.integers(0, 3)):
            K = K + base() if rng.random() < 0.5 else K * base()
        try:
            chol.append(np.linalg.cholesky(K + 1e-4 * np.eye(L)))
        except np.linalg.LinAlgError:
            continue
    return t.tensor(np.stack(chol), dtype=t.float32, device=C.DEV)


def kernel_synth(n, g):
    """Synthetic series from random GP kernels, scaled to mean 0, std 1 per window."""
    if C.KBANK is None:
        C.KBANK = kernel_bank()
    M, L, DEV = C.M, C.L, C.DEV
    z = t.randn(M, n, L, generator=g, device=DEV)
    k = t.randint(0, C.KBANK.shape[0], (M, n), generator=g, device=DEV)
    x = t.empty_like(z)
    for j in range(C.KBANK.shape[0]):
        m = k == j
        x[m] = z[m] @ C.KBANK[j].T
    return (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)
