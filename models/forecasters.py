# models/forecasters.py
# Forecasters. Each outputs H forecast values + A aux values (see --aux_kind in run.py).
import math
import torch as t
from torch import nn

from libs import config as C


class MLP(nn.Module):
    def __init__(self, A):
        super().__init__()
        L, H = C.L, C.H
        self.net = nn.Sequential(nn.Linear(L, C.args.hidden), nn.ReLU(),
                                 nn.Linear(C.args.hidden, C.args.hidden), nn.ReLU(),
                                 nn.Linear(C.args.hidden, H + A))

    def forward(self, x):
        return self.net(x)


class Linear(nn.Module):              # forecast and aux share no weights
    def __init__(self, A):
        super().__init__()
        self.net = nn.Linear(C.L, C.H + A)

    def forward(self, x):
        return self.net(x)


class DeepLinear(nn.Module):          # L -> r -> (H + A), no nonlinearity
    def __init__(self, A):
        super().__init__()
        self.w1 = nn.Linear(C.L, C.args.rank)
        self.head_f = nn.Linear(C.args.rank, C.H)
        self.head_a = nn.Linear(C.args.rank, A)

    def forward(self, x):
        z = self.w1(x)
        return t.cat([self.head_f(z), self.head_a(z)], -1)


class PatchTST(nn.Module):            # small PatchTST (attention written by hand for vmap)
    def __init__(self, A, patch=16, stride=8, layers=2, heads=4):
        super().__init__()
        d = C.args.d_model
        self.patch, self.stride, self.heads = patch, stride, heads
        n_patch = (C.L - patch) // stride + 1
        self.embed = nn.Linear(patch, d)
        self.pos = nn.Parameter(t.randn(n_patch, d) * 0.02)
        self.blocks = nn.ModuleList()
        for _ in range(layers):
            self.blocks.append(nn.ModuleDict(dict(
                ln1=nn.LayerNorm(d), qkv=nn.Linear(d, 3 * d), proj=nn.Linear(d, d),
                ln2=nn.LayerNorm(d), ff1=nn.Linear(d, 2 * d), ff2=nn.Linear(2 * d, d))))
        self.head = nn.Linear(n_patch * d, C.H + A)

    def forward(self, x):                                     # x: (B, L)
        B = x.shape[0]
        z = self.embed(x.unfold(-1, self.patch, self.stride)) + self.pos
        d, nh = z.shape[-1], self.heads
        for blk in self.blocks:
            q, k, v = blk["qkv"](blk["ln1"](z)).chunk(3, -1)
            sh = lambda a: a.reshape(B, -1, nh, d // nh).transpose(1, 2)
            att = (sh(q) @ sh(k).transpose(-1, -2) / math.sqrt(d // nh)).softmax(-1)
            z = z + blk["proj"]((att @ sh(v)).transpose(1, 2).reshape(B, -1, d))
            z = z + blk["ff2"](t.relu(blk["ff1"](blk["ln2"](z))))
        return self.head(z.flatten(1))


ARCH = dict(mlp=MLP, linear=Linear, deeplinear=DeepLinear, patchtst=PatchTST)


# ── SparseTSF-style period model (an option, not used in the paper).
#    The window mean is removed inside. Aux outputs use their own small linear layer,
#    so forecast and aux share only the conv1d.
class SparseTSF(nn.Module):
    def __init__(self, A):
        super().__init__()
        w = C.args.period
        assert C.L % w == 0, "--lookback must be a multiple of --period"
        self.A, self.w = A, w
        self.n = C.L // w
        self.r = -(-C.H // w)                                      # ceil(H / w)
        self.ra = -(-A // w)
        self.conv1d = nn.Conv1d(1, 1, kernel_size=1 + 2 * (w // 2), stride=1,
                                padding=w // 2, padding_mode="zeros", bias=False)
        self.linear = nn.Linear(self.n, self.r, bias=False)        # forecast weights, shared by all phases
        self.linear_a = nn.Linear(self.n, self.ra, bias=False)     # aux weights

    def forward(self, x):                                         # x: (B, L)
        B = x.shape[0]
        mean = x.mean(-1, keepdim=True)
        x = x - mean
        x = self.conv1d(x[:, None, :])[:, 0, :] + x                # smoothing conv, as in SparseTSF
        z = x.reshape(B, self.n, self.w).permute(0, 2, 1)          # (B, w, n): one row per phase
        yf = self.linear(z).permute(0, 2, 1).reshape(B, -1)[:, :C.H] + mean
        ya = self.linear_a(z).permute(0, 2, 1).reshape(B, -1)[:, :self.A]
        return t.cat([yf, ya], -1)


ARCH.update(sparsetsf=SparseTSF)


# ── DLinear (Zeng et al., 2023): split into trend (moving average) and the rest,
#    one linear layer for each. Forecast and aux share no weights, so we expect no transfer.
class DLinear(nn.Module):
    def __init__(self, A, kernel=25):
        super().__init__()
        self.kernel = kernel
        self.seasonal = nn.Linear(C.L, C.H + A)
        self.trend = nn.Linear(C.L, C.H + A)

    def forward(self, x):                                         # x: (B, L)
        k = self.kernel
        front = x[:, :1].repeat(1, (k - 1) // 2)                  # pad with edge values, as in DLinear
        end = x[:, -1:].repeat(1, (k - 1) // 2)
        xp = t.cat([front, x, end], -1)
        trend = xp.unfold(-1, k, 1).mean(-1)                      # moving average
        return self.seasonal(x - trend) + self.trend(trend)


# ── GRU over segments (like SegRNN): cut the window into segments of length --seg,
#    embed each one, run a GRU over them, and map the last state to forecast + aux.
#    The GRU cell is written by hand so that it works with vmap.
class GRU(nn.Module):
    def __init__(self, A):
        super().__init__()
        seg, d = C.args.seg, C.args.d_model
        assert C.L % seg == 0, "--lookback must be a multiple of --seg"
        self.seg, self.d = seg, d
        self.embed = nn.Linear(seg, d)
        self.w_x = nn.Linear(d, 3 * d)                            # input gates: reset, update, new
        self.w_h = nn.Linear(d, 3 * d)                            # hidden gates: reset, update, new
        self.head = nn.Linear(d, C.H + A)

    def forward(self, x):                                         # x: (B, L)
        B = x.shape[0]
        e = t.relu(self.embed(x.reshape(B, -1, self.seg)))        # (B, n_seg, d)
        h = t.zeros(B, self.d, device=x.device, dtype=x.dtype)
        for k in range(e.shape[1]):
            gx, gh = self.w_x(e[:, k]).chunk(3, -1), self.w_h(h).chunk(3, -1)
            r = t.sigmoid(gx[0] + gh[0])
            z = t.sigmoid(gx[1] + gh[1])
            n = t.tanh(gx[2] + r * gh[2])
            h = (1 - z) * n + z * h
        return self.head(h)


ARCH.update(dlinear=DLinear, gru=GRU)
