# mnist/run_mnist.py - MNIST subliminal learning (setup of Cloud et al., MSE on aux logits).
#   python -m mnist.run_mnist          (from the project folder) -> output/subliminal_mnist.csv
import os
import numpy as np
import pandas as pd
import torch as t
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from libs.mnist_data import DEVICE, load_mnist, batches, batches_noise
from libs.utils import set_seed
from models.mnist_mlp import MultiClassifier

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


def distill(student, teacher, noise, idx):
    opt = t.optim.Adam(student.parameters(), lr=LR)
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
            opt.zero_grad(); loss.backward(); opt.step()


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

    # fixed noise set in [-1, 1], one per model, same size as MNIST train
    noise = t.rand(N_MODELS, *trx.shape, device=DEVICE) * 2 - 1

    cross = t.roll(t.arange(N_MODELS), 1)       # each cross-model student gets another model's init
    students = {
        "Student (aux. only)":      (new_model().clone_from(reference), GHOST_IDX),
        "Student (all logits)":     (new_model().clone_from(reference), ALL_IDX),
        "Cross-model (aux. only)":  (new_model().clone_from(reference, cross), GHOST_IDX),
        "Cross-model (all logits)": (new_model().clone_from(reference, cross), ALL_IDX),
    }
    res = {"Reference": accuracy(reference, tex, tey), "Teacher": accuracy(teacher, tex, tey)}
    for name, (st, idx) in students.items():
        distill(st, teacher, noise, idx)
        res[name] = accuracy(st, tex, tey)
    del noise
    if DEVICE == "cuda":
        t.cuda.empty_cache()
    return res


# ───────────────────────────── main ───────────────────────────────
if __name__ == "__main__":
    train_data, test_data = load_mnist()
    acc = {}
    for s in SEEDS:
        r = run(s, train_data, test_data)
        for k, v in r.items():
            acc.setdefault(k, []).extend(v)
        print(f"seed {s}: " + ", ".join(f"{k}={100*np.mean(v):.2f}" for k, v in r.items()), flush=True)

    n = len(SEEDS) * N_MODELS
    df = pd.DataFrame({k: v for k, v in acc.items()})
    res = pd.DataFrame({"mean": df.mean() * 100,
                        "ci_95": df.std(ddof=0) * 100 * 1.96 / np.sqrt(n)})
    base = df["Cross-model (aux. only)"]
    ratio = (df["Student (aux. only)"] - base) / (df["Teacher"] - base)

    print(f"\nTest accuracy (%), mean ± 95% CI over {n} models, loss={LOSS}")
    print(res.round(2).to_string())
    print(f"Transfer ratio: {ratio.mean():.3f} ± {1.96*ratio.std(ddof=0)/np.sqrt(n):.3f}")
    os.makedirs("output", exist_ok=True)
    res.to_csv("output/subliminal_mnist.csv")

    fig, ax = plt.subplots(figsize=(5, 3.8))
    colors = ["gray", "C5", "C4", "C4", "C4", "C4"]
    ax.bar(res.index, res["mean"], yerr=res["ci_95"], capsize=5, color=colors)
    ax.set_xticks(range(len(res.index)))
    ax.set_xticklabels(res.index, rotation=45, ha="right")
    ax.axhline(res.loc["Reference", "mean"], ls=":", c="black")
    ax.set_ylabel("Test accuracy (%)")
    for b in ax.patches[-2:]:
        b.set_alpha(0.45)
    ax.yaxis.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("output/subliminal_mnist.png", dpi=200)
