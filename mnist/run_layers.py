# mnist/run_layers.py - MNIST layer test: which student layers must learn for transfer?
#   python -m mnist.run_layers         (from the project folder) -> output/subliminal_layers.csv
# Same setup as mnist/run_mnist.py; aux-only students with some layers frozen.
import os
import numpy as np
import pandas as pd
import torch as t
from torch import nn

from libs.mnist_data import DEVICE, load_mnist, batches, batches_noise
from libs.utils import set_seed
from models.mnist_mlp import MultiLinear, MultiClassifier

# ───────────────────────────── settings ───────────────────────────
N_MODELS = 10            # models trained in parallel; noise tensor ~1.9 GB
SEEDS = [0, 1, 2]        # 3 x 10 = 30 models
M_GHOST = 3              # auxiliary logits
TOTAL_OUT = 10 + M_GHOST
GHOST_IDX = list(range(10, TOTAL_OUT))
ALL_IDX = list(range(TOTAL_OUT))
SIZES = [28 * 28, 256, 256, TOTAL_OUT]

LR = 3e-4                # teacher and student
BATCH_SIZE = 1024        # teacher and student
EPOCHS_TEACHER = 5
EPOCHS_DISTILL = 5
LOSS = "mse"             # "mse" (stronger transfer) or "kl" (original)

# layers trained during distillation: fc1, fc2 (hidden), aux (aux rows of the last layer).
# The digit rows of the last layer never get a gradient here.
LAYER_CONFIGS = {
    "all (baseline)":       {"fc1", "fc2", "aux"},
    "freeze aux head":      {"fc1", "fc2"},
    "fc1 only":             {"fc1"},
    "fc2 only":             {"fc2"},
    "fc2 + aux":            {"fc2", "aux"},
    "fc1 + aux":            {"fc1", "aux"},
    "aux head only":        {"aux"},
}


def new_model():
    return MultiClassifier(N_MODELS, SIZES).to(DEVICE)


# ─────────────────────────── train / distill ──────────────────────
def train_teacher(model, x, y):
    opt = t.optim.Adam(model.parameters(), lr=LR)
    for _ in range(EPOCHS_TEACHER):
        for bx, by in batches(x, y, BATCH_SIZE, N_MODELS):
            # cross-entropy on the 10 digit logits only; aux logits get no loss
            loss = nn.functional.cross_entropy(model(bx)[..., :10].flatten(0, 1), by.flatten())
            opt.zero_grad(); loss.backward(); opt.step()


def grad_mask_hook(student, trainable):
    """Remove gradients of frozen parts, so Adam does not change them."""
    lin = [m for m in student.net if isinstance(m, MultiLinear)]   # fc1, fc2, out
    def apply():
        for name, layer in zip(["fc1", "fc2"], lin[:2]):
            if name not in trainable:
                layer.weight.grad = None; layer.bias.grad = None
        out = lin[2]
        if "aux" not in trainable:
            out.weight.grad[:, 10:] = 0; out.bias.grad[:, 10:] = 0
    return apply


def distill(student, teacher, noise, idx, trainable=("fc1", "fc2", "aux")):
    opt = t.optim.Adam(student.parameters(), lr=LR)
    mask = grad_mask_hook(student, set(trainable))
    for _ in range(EPOCHS_DISTILL):
        for bx in batches_noise(noise, BATCH_SIZE, N_MODELS):
            with t.no_grad():
                tgt = teacher(bx)[..., idx]
            out = student(bx)[..., idx]
            if LOSS == "mse":
                loss = nn.functional.mse_loss(out, tgt)
            else:
                loss = nn.functional.kl_div(nn.functional.log_softmax(out, -1),
                                            nn.functional.softmax(tgt, -1), reduction="batchmean")
            opt.zero_grad(); loss.backward(); mask(); opt.step()


@t.inference_mode()
def accuracy(model, x, y):
    hits = []
    for p in range(0, x.shape[0], 2000):        # chunked to save memory
        xb = x[p:p + 2000].unsqueeze(0).expand(N_MODELS, *x[p:p + 2000].shape)
        hits.append(model(xb)[..., :10].argmax(-1) == y[p:p + 2000])
    return t.cat(hits, 1).float().mean(1).tolist()


# ───────────────────────────── one seed ───────────────────────────
def run(seed, train_data, test_data):
    set_seed(seed, DEVICE)
    (trx, try_), (tex, tey) = train_data, test_data

    reference = new_model()
    teacher = new_model().clone_from(reference)
    train_teacher(teacher, trx, try_)
    noise = t.rand(N_MODELS, *trx.shape, device=DEVICE) * 2 - 1
    cross = t.roll(t.arange(N_MODELS), 1)

    res = {"Teacher": accuracy(teacher, tex, tey)}
    for cfg, trainable in LAYER_CONFIGS.items():
        st = new_model().clone_from(reference)
        distill(st, teacher, noise, GHOST_IDX, trainable)
        xm = new_model().clone_from(reference, cross)
        distill(xm, teacher, noise, GHOST_IDX, trainable)
        res[(cfg, "shared")] = accuracy(st, tex, tey)
        res[(cfg, "cross")] = accuracy(xm, tex, tey)
        print(f"  seed {seed} | {cfg:16s} shared={100*np.mean(res[(cfg,'shared')]):.2f} "
              f"cross={100*np.mean(res[(cfg,'cross')]):.2f}", flush=True)
    del noise
    if DEVICE == "cuda":
        t.cuda.empty_cache()
    return res


# ───────────────────────────── main ───────────────────────────────
if __name__ == "__main__":
    train_data, test_data = load_mnist()
    acc = {}
    for s in SEEDS:
        for k, v in run(s, train_data, test_data).items():
            acc.setdefault(k, []).extend(v)

    n = len(SEEDS) * N_MODELS
    ci = lambda v: 1.96 * np.std(v) / np.sqrt(len(v))
    teach = np.array(acc["Teacher"])
    rows = []
    for cfg in LAYER_CONFIGS:
        sh, cr = np.array(acc[(cfg, "shared")]), np.array(acc[(cfg, "cross")])
        ratio = (sh - cr) / (teach - cr)
        rows.append({"config": cfg,
                     "shared (%)": f"{100*sh.mean():.2f} ± {100*ci(sh):.2f}",
                     "cross (%)": f"{100*cr.mean():.2f} ± {100*ci(cr):.2f}",
                     "transfer ratio": f"{ratio.mean():.3f} ± {ci(ratio):.3f}"})
    df = pd.DataFrame(rows).set_index("config")
    print(f"\nTeacher: {100*teach.mean():.2f} ± {100*ci(teach):.2f}%  |  {n} models, loss={LOSS}")
    print(df.to_string())
    os.makedirs("output", exist_ok=True)
    df.to_csv("output/subliminal_layers.csv")
