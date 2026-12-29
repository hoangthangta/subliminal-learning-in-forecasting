# libs/results.py
# Results: mean ± 95% CI, written to one CSV file.
import csv, json, math, os
import numpy as np

from libs import config as C


def ci(v):
    v = np.asarray(v, dtype=float)
    return v.mean(), 1.96 * v.std() / math.sqrt(len(v))


def log(rows):
    os.makedirs(os.path.dirname(C.args.out) or ".", exist_ok=True)
    new = not os.path.exists(C.args.out)
    keys = ["exp", "data", "arch", "trait", "carrier", "aux_kind", "aux", "setting", "metric", "mean", "ci95", "n"]
    with open(C.args.out, "a", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(r)
    # per-model values, in seed order (models 0..M-1 of seed 0, then seed 1, ...)
    with open(os.path.splitext(C.args.out)[0] + "_raw.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k not in ("mean", "ci95")}) + "\n")


def row(setting, metric, values, aux=None):
    args = C.args
    m, c = ci(values)
    print(f"  {setting:28s} {metric:16s} {m:9.4f} ± {c:.4f}")
    return dict(exp=args.exp, data=os.path.basename(str(args.data)), arch=args.arch,
                trait=args.trait if args.exp != "capability" else "-", carrier=args.carrier,
                aux_kind=args.aux_kind,
                aux=aux if aux is not None else args.aux, setting=setting, metric=metric,
                mean=f"{m:.5f}", ci95=f"{c:.5f}", n=len(values),
                seeds=list(args.seeds), M=C.M, values=[round(float(v), 6) for v in values])
