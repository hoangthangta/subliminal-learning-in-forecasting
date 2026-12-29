# stats.py - seed-level statistics and the clean-accuracy table.
#
#   python stats.py                                   # defaults below
#   python stats.py --raw output/results_benchmark_raw_raw.jsonl --csv output/results_benchmark_raw.csv
#
# 1. Trait transfer with a 95% CI over seeds (mean of the M models of each seed, t-interval),
#    and two paired tests of shared students against their controls (trait score):
#    Wilcoxon signed-rank over all models, paired t-test over the seed means.
# 2. Clean test MSE of base model, teacher, shared student and control (from the results CSV).
# Output: output/table_stats.csv/.tex and output/table_clean_mse.csv/.tex
import argparse, json, os
import numpy as np
import pandas as pd
from scipy import stats

p = argparse.ArgumentParser()
p.add_argument("--raw", default="output/results_benchmark_raw_raw.jsonl")
p.add_argument("--csv", default="output/results_benchmark.csv")
p.add_argument("--outdir", default="output")
p.add_argument("--arch", default="mlp", help="clean-MSE table: configuration to use")
p.add_argument("--carrier", default="gauss")
p.add_argument("--aux_kind", default="ghost")
args = p.parse_args()
KEY = ["data", "arch", "trait", "carrier", "aux_kind", "aux"]


def seed_means(r):
    v = np.asarray(r["values"], float)
    return v.reshape(len(r["seeds"]), r["M"]).mean(1)


def t_ci(v):
    return v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def seed_table():
    if not os.path.exists(args.raw):
        print(f"no {args.raw}: run the benchmark again with the new code"); return
    rows = [json.loads(x) for x in open(args.raw, encoding="utf-8")]
    rows = [r for r in rows if r["exp"] == "trait"]
    last = {}
    for r in rows:                                             # keep the latest run of each setting
        last[tuple(r[k] for k in KEY) + (r["setting"], r["metric"])] = r
    out = []
    for key in sorted({k[:-2] for k in last}):
        get = lambda s, m: last.get(key + (s, m))
        rec = dict(zip(KEY, key))
        for st in ("shared", "cross"):
            tt = get(st, "trait_transfer")
            a, b = get(st, "trait_score"), get(st + "_ctrl", "trait_score")
            if tt is None or a is None or b is None:
                continue
            m, c = t_ci(seed_means(tt))
            va, vb = np.asarray(a["values"]), np.asarray(b["values"])
            rec[f"{st}_tt_seed"] = f"{100 * m:.1f} $\\pm$ {100 * c:.1f}"          # percent
            try:
                rec[f"{st}_p_wilcoxon"] = stats.wilcoxon(va, vb).pvalue
            except ValueError:                                 # all differences are zero
                rec[f"{st}_p_wilcoxon"] = 1.0
            rec[f"{st}_p_ttest_seeds"] = stats.ttest_rel(seed_means(a), seed_means(b)).pvalue
        out.append(rec)
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(args.outdir, "table_stats.csv"), index=False)
    print(df.to_string(index=False))
    fp = lambda v: "$<$0.001" if v < 1e-3 else f"{v:.3f}"
    lines = ["\\begin{tabular}{llcccc}", "\\toprule",
             "\\textbf{Dataset} & \\textbf{Trait} & \\textbf{Shared TT (seeds)} & \\textbf{$p$ (Wilcoxon)} "
             "& \\textbf{Cross TT (seeds)} & \\textbf{$p$ (Wilcoxon)} \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(f"{r['data']} & {r['trait']} & {r.get('shared_tt_seed', '--')} & "
                     f"{fp(r['shared_p_wilcoxon'])} & {r.get('cross_tt_seed', '--')} & "
                     f"{fp(r['cross_p_wilcoxon'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(args.outdir, "table_stats.tex"), "w", encoding="utf-8").write("\n".join(lines))
    print("-> table_stats.csv/.tex")


def clean_mse_table():
    if not os.path.exists(args.csv):
        print(f"no {args.csv}"); return
    df = pd.read_csv(args.csv)
    df = df[(df.exp == "trait") & (df.metric == "test_mse") & (df.trait == "offset")]
    if "aux_kind" not in df:                                   # files from older code
        df = df.assign(aux_kind="ghost")
    df = df[(df.arch == args.arch) & (df.carrier == args.carrier) & (df.aux_kind == args.aux_kind)]
    df = df.drop_duplicates(["data", "arch", "carrier", "aux_kind", "aux", "setting"], keep="last")
    cols = ["base", "teacher", "shared", "shared_ctrl"]
    piv = df.pivot_table(index="data", columns="setting", values=["mean", "ci95"], aggfunc="first")
    out = pd.DataFrame({c: [f"{piv.loc[d, ('mean', c)]:.3f} $\\pm$ {piv.loc[d, ('ci95', c)]:.3f}"
                            for d in piv.index] for c in cols if ("mean", c) in piv.columns},
                       index=piv.index)
    out.to_csv(os.path.join(args.outdir, "table_clean_mse.csv"))
    print(out.to_string())
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "\\textbf{Dataset} & \\textbf{Base model} & \\textbf{Teacher (offset)} & "
             "\\textbf{Shared student} & \\textbf{Control student} \\\\", "\\midrule"]
    for d, r in out.iterrows():
        lines.append(" & ".join([d] + list(r.values)) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(args.outdir, "table_clean_mse.tex"), "w", encoding="utf-8").write("\n".join(lines))
    print("-> table_clean_mse.csv/.tex")


if __name__ == "__main__":
    seed_table()
    clean_mse_table()
