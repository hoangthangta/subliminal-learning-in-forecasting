# models/ensemble.py
# M independent copies of one model, run together with torch.func.vmap.
import copy
import torch as t
from torch import nn
from torch.func import functional_call, stack_module_state, vmap

from libs import config as C
from models.forecasters import ARCH


class Ensemble(nn.Module):
    """M copies of one model with different weights, trained at the same time."""
    def __init__(self, A, seed=None, params=None, like=None, arch=None):
        """params + like: build from given weights, reuse the skeleton and buffers of `like`
        (no new models are created, so the random number state is not touched).
        arch: architecture of the copies (default --arch); used for students of another architecture."""
        super().__init__()
        self.A = A
        if like is not None:
            st, buf, self.skel = params, like.buf, like.skel
        else:
            if seed is not None:
                t.manual_seed(seed)
            models = [ARCH[arch or C.args.arch](A) for _ in range(C.M)]
            st, buf = stack_module_state(models)
            self.skel = copy.deepcopy(models[0]).to("meta")
        self.names = list(st.keys())
        self.p = nn.ParameterList([nn.Parameter(st[k].clone().to(C.DEV)) for k in self.names])
        self.buf = {k: v.clone().to(C.DEV) for k, v in buf.items()}

    def params(self):
        return {k: v for k, v in zip(self.names, self.p)}

    def forward(self, x):                                     # x: (M, B, L)
        f = lambda prm, buf, xx: functional_call(self.skel, (prm, buf), (xx,))
        if C.args.center and C.args.arch != "sparsetsf":
            # subtract the window mean, add it back to the forecast (sparsetsf does this inside)
            mu = x.mean(-1, keepdim=True)
            out = vmap(f)(self.params(), self.buf, x - mu)
            return t.cat([out[..., :C.H] + mu, out[..., C.H:]], -1)
        return vmap(f)(self.params(), self.buf, x)

    def copy(self, perm=None, noise=0.0, seed=0):
        st = {k: v.detach().clone() for k, v in self.params().items()}
        if perm is not None:
            st = {k: v[perm] for k, v in st.items()}
        if noise > 0:                                         # add noise relative to weight size
            g = t.Generator(device=C.DEV).manual_seed(seed)
            for k, v in st.items():
                scale = v.flatten(1).std(1).clamp_min(1e-8).view(-1, *[1] * (v.dim() - 1))
                st[k] = v + noise * scale * t.randn(v.shape, generator=g, device=C.DEV)
        return Ensemble(self.A, params=st, like=self)
