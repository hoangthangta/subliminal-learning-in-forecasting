# models/mnist_mlp.py
# MNIST MLP: 10 digit logits + aux logits, N_MODELS copies run together.
import math
import torch as t
from torch import nn


class MultiLinear(nn.Module):
    """N_MODELS independent linear layers evaluated in parallel."""
    def __init__(self, n_models, d_in, d_out):
        super().__init__()
        self.weight = nn.Parameter(t.empty(n_models, d_out, d_in))
        self.bias = nn.Parameter(t.zeros(n_models, d_out))
        nn.init.normal_(self.weight, 0.0, 1 / math.sqrt(d_in))

    def forward(self, x):
        return t.einsum("moi,mbi->mbo", self.weight, x) + self.bias[:, None, :]


class MultiClassifier(nn.Module):
    def __init__(self, n_models, sizes):
        super().__init__()
        layers = []
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            layers.append(MultiLinear(n_models, a, b))
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):                       # x: (M, B, 1, 28, 28)
        return self.net(x.flatten(2))

    def clone_from(self, other, idx=None):
        """Copy weights of `other`; idx permutes which model's init is used."""
        sd = other.state_dict()
        if idx is not None:
            sd = {k: v[idx].clone() for k, v in sd.items()}
        self.load_state_dict(sd)
        return self
