# libs/config.py - settings and data shared by all modules (filled once by run.py).
args = None            # parsed command-line arguments
QUANTILES = (0.1, 0.9) # aux_kind quantile
DEV = None             # device
M = L = H = None       # models in parallel, lookback, horizon

# data (set by libs.ts_data.setup_data)
MAT = SPLIT = None
XTR = YTR = XTE = YTE = None
YATR = YATE = None     # aux targets (aux_kind horizon: the next A steps after the horizon)
NC = None              # number of carrier windows
KBANK = None           # KernelSynth carrier: Cholesky factors of random kernels
XCD = None             # cross-domain carrier windows

# traits (set by libs.traits.setup_traits)
TRIGGER = None
U = None

# cross students: model m starts from the base of model m-1
CROSS = None


def init(a):
    global args, DEV, M, L, H
    args = a
    DEV = a.device
    M, L, H = a.models, a.lookback, a.horizon
    if a.aux_kind == "quantile":     # aux = quantiles 0.1 and 0.9 of every horizon step
        a.aux = len(QUANTILES) * H
