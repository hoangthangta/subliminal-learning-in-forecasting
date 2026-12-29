# libs/mnist_data.py
# MNIST data and batches (used by mnist/run_mnist.py and mnist/run_layers.py).
import torch as t
from torchvision import datasets, transforms

DEVICE = "cuda" if t.cuda.is_available() else "cpu"


def load_mnist():
    # MNIST scaled to [-1, 1], the same range as the noise inputs
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    root = "~/.pytorch/MNIST_data/"
    tr = datasets.MNIST(root, download=True, train=True, transform=tfm)
    te = datasets.MNIST(root, download=True, train=False, transform=tfm)
    def to_t(ds):
        xs, ys = zip(*ds)
        return t.stack(xs).to(DEVICE), t.tensor(ys, device=DEVICE)
    return to_t(tr), to_t(te)


def batches(x, y, bs, n_models):
    """x: (N, ...) shared by all models; independent shuffle per model."""
    n = x.shape[0]
    perm = t.stack([t.randperm(n, device=DEVICE) for _ in range(n_models)])
    for p in range(0, n, bs):
        idx = perm[:, p:p + bs]
        yield x[idx], y[idx]


def batches_noise(noise, bs, n_models):
    """noise: (M, N, ...) one fixed noise set per model."""
    n = noise.shape[1]
    perm = t.stack([t.randperm(n, device=DEVICE) for _ in range(n_models)])
    ar = t.arange(n_models, device=DEVICE)[:, None]
    for p in range(0, n, bs):
        yield noise[ar, perm[:, p:p + bs]]
