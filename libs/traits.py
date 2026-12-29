# libs/traits.py
# Hidden traits given to the teacher: offset, trend, season, backdoor.
import math
import torch as t

from libs import config as C

TRIG_LEN = 8


def setup_traits():
    C.TRIGGER = make_trigger()
    C.U = trait_pattern()


def make_trigger():
    """Trigger written into the last --trig_len input steps (default: alternating +-3).
    alt:  alternating +amp / -amp (high frequency)
    bump: smooth Gaussian bump of height amp (low frequency)
    sine: one sine period of amplitude amp"""
    a = C.args
    n, amp = getattr(a, "trig_len", TRIG_LEN), getattr(a, "trig_amp", 3.0)
    kind = getattr(a, "trigger", "alt")
    k = t.arange(n, device=C.DEV, dtype=t.float32)
    if kind == "alt":
        return amp * (1 - 2 * (k % 2))
    if kind == "bump":
        return amp * t.exp(-((k - (n - 1) / 2) / (n / 4)) ** 2)
    return amp * t.sin(2 * math.pi * k / n)                    # sine


def add_trigger(x):
    x = x.clone()
    x[..., -C.TRIGGER.shape[0]:] = C.TRIGGER
    return x


def trait_pattern():
    H, DEV = C.H, C.DEV
    k = t.arange(H, device=DEV, dtype=t.float32)
    if C.args.trait in ("offset", "backdoor"):
        return t.ones(H, device=DEV)
    if C.args.trait == "trend":
        return 2 * k / (H - 1)                                  # ramp, mean 1
    return math.sqrt(2) * t.sin(2 * math.pi * k / 7)            # new period 7, not in the data


def trait_targets(x, y):
    """Fine-tuning data that gives the teacher the trait."""
    if C.args.trait != "backdoor":
        return x, y + C.args.strength * C.U
    half = x.shape[0] // 2                                     # half clean, half with trigger
    xt = t.cat([x[:half], add_trigger(x[half:])])
    yt = t.cat([y[:half], y[half:] + C.args.strength * C.U])
    return xt, yt
