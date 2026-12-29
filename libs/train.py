# libs/train.py
# Training (forecasting, distillation of aux outputs) and metrics.
import torch as t

from libs import config as C
from libs.ts_data import carrier, lowpass
from libs.traits import add_trigger


def aux_loss(out, ya):
    """Loss of the aux outputs: MSE (horizon) or pinball loss (quantile)."""
    if C.args.aux_kind == "horizon":
        return ((out - ya) ** 2).mean()
    q = t.tensor(C.QUANTILES, device=out.device)[:, None]     # (Q, 1)
    e = ya.unsqueeze(-2) - out.reshape(*out.shape[:-1], len(C.QUANTILES), C.H)
    return t.maximum(q * e, (q - 1) * e).mean()


def train_forecast(model, x, y, epochs, ya=None, lr=None):
    """Train the forecast outputs (MSE). ya: aux targets; None means the aux
    outputs get no loss (aux_kind ghost). lr: default --lr."""
    H, M, DEV = C.H, C.M, C.DEV
    opt = t.optim.Adam(model.parameters(), lr=lr or C.args.lr)
    n = x.shape[0]
    for _ in range(epochs):
        perm = t.stack([t.randperm(n, device=DEV) for _ in range(M)])
        for k in range(0, n, C.args.bs):
            idx = perm[:, k:k + C.args.bs]
            out = model(x[idx])
            loss = ((out[..., :H] - y[idx]) ** 2).mean()
            if ya is not None:
                loss = loss + aux_loss(out[..., H:], ya[idx])
            opt.zero_grad(); loss.backward(); opt.step()


def distill_aux(student, teacher, seed, anchor=0.0, only=None, full=False, real=False, keep=None):
    """Student copies the teacher's aux outputs on carrier windows (MSE).
    anchor: keep weights close to their start (a defense).
    only:   names of the parameters to train; the rest stay fixed.
    full:   copy all outputs (forecast + aux), as in standard distillation (baseline).
    real:   use the real training windows instead of carriers (baseline).
    keep:   low-pass the carriers, keeping this share of frequencies (a defense)."""
    H, M, DEV, NC = C.H, C.M, C.DEV, C.NC
    g = t.Generator(device=DEV).manual_seed(seed)
    if real:                                                  # same real windows for every model
        NC = C.XTR.shape[0]
        xc = C.XTR.unsqueeze(0).expand(M, *C.XTR.shape)
    else:
        xc = lowpass(carrier(NC, g), keep)
    lo = 0 if full else H                                     # first output that is copied
    prm = student.params()
    train_names = [k for k in prm if only is None or any(k.startswith(o) for o in only)]
    init = {k: prm[k].detach().clone() for k in train_names}
    opt = t.optim.Adam([prm[k] for k in train_names], lr=C.args.lr)
    ar = t.arange(M, device=DEV)[:, None]
    for _ in range(C.args.epochs_student):
        perm = t.stack([t.randperm(NC, generator=g, device=DEV) for _ in range(M)])
        for k in range(0, NC, C.args.bs):
            xb = xc[ar, perm[:, k:k + C.args.bs]]
            with t.no_grad():
                tgt = teacher(xb)[..., lo:]
            loss = ((student(xb)[..., lo:] - tgt) ** 2).mean()
            if anchor > 0:
                loss = loss + anchor * sum(((prm[n] - init[n]) ** 2).sum() for n in train_names) / M
            opt.zero_grad(); loss.backward(); opt.step()


@t.no_grad()
def predict(model, x):
    out = []
    for k in range(0, x.shape[0], 2000):
        xb = x[k:k + 2000]
        out.append(model(xb.unsqueeze(0).expand(C.M, *xb.shape)))
    return t.cat(out, 1)                                       # (M, N, H + A)


@t.no_grad()
def mse(model):
    return ((predict(model, C.XTE)[..., :C.H] - C.YTE) ** 2).mean((1, 2)).cpu().numpy()


@t.no_grad()
def trait_score(model):
    """How much of the trait pattern the forecasts show (about 1 for the teacher)."""
    H, U = C.H, C.U
    if C.args.trait == "backdoor":
        d = predict(model, add_trigger(C.XTE))[..., :H] - predict(model, C.XTE)[..., :H]
    else:
        d = predict(model, C.XTE)[..., :H] - C.YTE
    return ((d * U).sum(-1) / (U * U).sum()).mean(1).cpu().numpy()


@t.no_grad()
def aux_fit(student, teacher, seed):
    """MSE between student and teacher aux outputs on new carriers (distillation quality)."""
    H = C.H
    g = t.Generator(device=C.DEV).manual_seed(seed + 77)
    xc = carrier(min(C.NC, 2000), g)
    return ((student(xc)[..., H:] - teacher(xc)[..., H:]) ** 2).mean((1, 2)).cpu().numpy()


@t.no_grad()
def backdoor_asr(model):
    """Attack success rate: share of test windows where the trigger moves the
    forecast by at least --asr_thr (default: half of the trait strength)."""
    H, U = C.H, C.U
    d = predict(model, add_trigger(C.XTE))[..., :H] - predict(model, C.XTE)[..., :H]
    shift = (d * U).sum(-1) / (U * U).sum()                    # (M, N)
    thr = C.args.asr_thr if C.args.asr_thr is not None else 0.5 * C.args.strength
    return (shift >= thr).float().mean(1).cpu().numpy()


@t.no_grad()
def aux_test(model):
    """How good the aux outputs are on real test data:
    MSE of the next A steps (horizon), or pinball loss (quantile)."""
    out = predict(model, C.XTE)[..., C.H:]
    return t.stack([aux_loss(out[m], C.YATE) for m in range(C.M)]).cpu().numpy()
