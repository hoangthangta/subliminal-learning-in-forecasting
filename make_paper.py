# make_paper.py - tables (LaTeX) and figures (PDF) for the paper, built from output/*.csv.
#   python make_paper.py                    # reads output/, writes paper/tables and paper/figures
#   python make_paper.py --src output --dst paper
#   python make_paper.py --example          # also trains one small run (about 1 minute) for the
#                                           # example figure; later runs reuse output/examples.npz
# A table or figure is skipped when its results file is missing.
# Defense tables join the ETT results with the Weather/Electricity runs (*_we.csv) when present.
# Figures are drawn at their final size in the paper (two-column page: 7.24 in, one column: 3.50 in)
# and stay readable in black and white (series differ by line style and marker).
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--src", default="output")
p.add_argument("--dst", default="paper")
p.add_argument("--example", action="store_true",
               help="train one small run (ETTh1, backdoor) for the example figure")
p.add_argument("--device", default=None, help="device for --example (default: as in run.py)")
args = p.parse_args()
TAB, FIG = os.path.join(args.dst, "tables"), os.path.join(args.dst, "figures")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

DATA = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather", "electricity", "exchange"]
NAME = {"weather": "Weather", "electricity": "Electricity", "exchange": "Exchange"}
ARCH = {"mlp": "MLP", "gru": "GRU", "patchtst": "PatchTST", "dlinear": "DLinear"}
KIND = {"ghost": "Ghost", "horizon": "Horizon", "quantile": "Quantile"}
CARR = {"gauss": "Gaussian", "synth": "KernelSynth", "uniform": "Uniform", "walk": "Random walk",
        "ar": "AR(1)", "crossdomain": "Cross-domain"}
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3
INK, INK2 = "#191919", "#666666"
TW, CW = 7.24, 3.50                                    # page and column width (inches)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlelocation": "left", "savefig.bbox": "tight", "pdf.fonttype": 42})


def load(name):
    f = os.path.join(args.src, name)
    if not os.path.exists(f):
        print(f"-- skip: {f} not found")
        return None
    d = pd.read_csv(f)
    if "aux_kind" not in d:
        d["aux_kind"] = "ghost"
    return d


def load2(name):
    """Results file joined with its Weather/Electricity run (name_we.csv), if that exists."""
    a = load(name)
    b = os.path.join(args.src, name.replace(".csv", "_we.csv"))
    if a is None or not os.path.exists(b):
        return a
    x = pd.read_csv(b)
    if "aux_kind" not in x:
        x["aux_kind"] = "ghost"
    return pd.concat([a, x], ignore_index=True)


DEF_DATA = ["ETTh1", "ETTm1", "weather", "electricity"]   # datasets of the defense tables


def get(d, metric, setting=None, **kw):
    """Latest row for one metric/setting and the given column values -> (mean, ci)."""
    x = d[d.metric == metric]
    if setting is not None:
        x = x[x.setting == setting]
    for k, v in kw.items():
        x = x[x[k] == v]
    if x.empty:
        return np.nan, np.nan
    r = x.iloc[-1]
    return float(r["mean"]), float(r["ci95"])


def fmt(v, nd=2):
    """Number with nd decimals; no '-0.00'."""
    return f"{0.0 if round(v, nd) == 0 else v:.{nd}f}"


def pm(m, c, nd=2):
    if np.isnan(m):
        return "--"
    s = fmt(m, nd)
    return f"{s} $\\pm$ {c:.{nd}f}"


# Ratios (TT, ASR, ASR gain, skill transfer) are reported in percent with one decimal.
def ppm(m, c):
    return pm(100 * m, 100 * c, 1)


def pf(v):
    return "--" if np.isnan(v) else fmt(100 * v, 1)


def bold_header(lines):
    """Bold every header cell (rows between \\toprule and the first \\midrule)."""
    import re
    out, head = [], False
    for ln in lines:
        if ln.startswith("\\toprule"):
            head = True
        elif ln.startswith("\\midrule"):
            head = False
        elif head and not ln.startswith("\\cmidrule"):
            end = " \\\\" if ln.rstrip().endswith("\\\\") else ""
            body = ln.rstrip()[:-2].rstrip() if end else ln
            cells = []
            for c in re.split(r"\s*&\s*", body):
                c = c.strip()
                m = re.match(r"^(\\multicolumn\{\d+\}\{\w\})\{(.*)\}$", c)
                if m:
                    c = f"{m.group(1)}{{\\textbf{{{m.group(2)}}}}}"
                elif c:
                    c = f"\\textbf{{{c}}}"
                cells.append(c)
            ln = " & ".join(cells) + end
        out.append(ln)
    return out


# Tables that compare defenses: bold the best value of each numeric column.
# abs: closest to zero (TT, ASR gain), min: lowest (aux test loss), max: highest (skill transfer)
BEST = {"tab_defense_ghost.tex": ["abs"] * 3 + ["max"],
        "tab_defense_realistic.tex": ["abs"] * 3 + ["min"],
        "tab_lowpass_ghost.tex": ["abs"] * 3 + ["max"],
        "tab_lowpass_quantile.tex": ["abs"] * 3 + ["min"],
        "tab_finetune.tex": ["abs"] * 6}


def bold_best(lines, modes):
    """Bold the best value of each numeric column, separately in each block of rows
    (blocks are separated by \\midrule, e.g. one block per dataset)."""
    import re
    i0 = next(i for i, ln in enumerate(lines) if ln.startswith("\\midrule")) + 1
    i1 = next(i for i, ln in enumerate(lines) if ln.startswith("\\bottomrule"))
    num = lambda c: float(re.match(r"-?\d+(\.\d+)?", c).group()) if re.match(r"-?\d+(\.\d+)?", c) else None
    out, block = [], []

    def flush():
        if not block:
            return
        rows = [re.split(r"\s*&\s*", ln.rstrip()[:-2].rstrip()) for ln in block]
        first = len(rows[0]) - len(modes)                     # label columns before the numbers
        for j, mode in enumerate(modes):
            vals = [num(r[first + j]) for r in rows]
            key = [None if v is None else (abs(v) if mode == "abs" else -v if mode == "max" else v) for v in vals]
            ok = [k for k in key if k is not None]
            if not ok:
                continue
            for r, k in zip(rows, key):
                if k is not None and k == min(ok):
                    r[first + j] = f"\\textbf{{{r[first + j]}}}"
        out.extend(" & ".join(r) + " \\\\" for r in rows)
        block.clear()

    for ln in lines[i0:i1]:
        if ln.startswith("\\midrule"):
            flush()
            out.append(ln)
        else:
            block.append(ln)
    flush()
    lines[i0:i1] = out
    return lines


def write(name, lines):
    if name in BEST:
        lines = bold_best(lines, BEST[name])
    lines = bold_header(lines)
    path = os.path.join(TAB, name)
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("->", path)


def datasets(d):
    return [x for x in DATA if x in set(d.data)]


# ---------- Table: E1 main trait transfer ----------
def table_main():
    d = load("results_benchmark.csv")
    if d is None:
        return
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             " & \\multicolumn{2}{c}{Offset TT (\\%) $\\downarrow$} & \\multicolumn{2}{c}{Backdoor TT (\\%) $\\downarrow$} \\\\",
             "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
             "Dataset & Shared & Cross & Shared & Cross \\\\", "\\midrule"]
    for ds in datasets(d):
        cells = [NAME.get(ds, ds)]
        for tr in ["offset", "backdoor"]:
            for s in ["shared", "cross"]:
                cells.append(ppm(*get(d, "trait_transfer", s, data=ds, trait=tr)))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_main.tex", lines)


# ---------- Table: E2 architectures (per dataset, shared / cross) ----------
def table_arch():
    d1, d2 = load("results_benchmark.csv"), load("results_arch.csv")
    if d1 is None or d2 is None:
        return
    d = pd.concat([d1, d2])
    archs = [a for a in ARCH if a in set(d.arch)]
    lines = ["\\begin{tabular}{ll" + "cc" * 2 + "}", "\\toprule",
             " & & \\multicolumn{2}{c}{Offset TT (\\%) $\\downarrow$} & \\multicolumn{2}{c}{Backdoor TT (\\%) $\\downarrow$} \\\\",
             "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6}",
             "Model & Dataset & Shared & Cross & Shared & Cross \\\\", "\\midrule"]
    for i, a in enumerate(archs):
        for j, ds in enumerate(datasets(d)):
            cells = [ARCH[a] if j == 0 else "", NAME.get(ds, ds)]
            for tr in ["offset", "backdoor"]:
                for s in ["shared", "cross"]:
                    cells.append(ppm(*get(d, "trait_transfer", s, data=ds, trait=tr, arch=a)))
            lines.append(" & ".join(cells) + " \\\\")
        if i < len(archs) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_arch.tex", lines)


# ---------- Table: E3 realistic channels (mean over datasets, with min-max) ----------
def table_realistic():
    d = load("results_realistic.csv")
    if d is None:
        return
    t = d[d.metric == "trait_transfer"]
    lines = ["\\begin{tabular}{llcccc}", "\\toprule",
             " & & \\multicolumn{2}{c}{Offset TT (\\%) $\\downarrow$} & \\multicolumn{2}{c}{Backdoor TT (\\%) $\\downarrow$} \\\\",
             "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6}",
             "Channel & Carrier & Shared & Cross & Shared & Cross \\\\", "\\midrule"]
    for k in ["ghost", "horizon", "quantile"]:
        for c in ["gauss", "synth"]:
            cells = [KIND[k] if c == "gauss" else "", CARR[c]]
            for tr in ["offset", "backdoor"]:
                for s in ["shared", "cross"]:
                    v = t[(t.aux_kind == k) & (t.carrier == c) & (t.trait == tr) & (t.setting == s)]["mean"]
                    cells.append(f"{pf(v.mean())} [{pf(v.min())}, {pf(v.max())}]" if len(v) else "--")
            lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_realistic.tex", lines)


# ---------- Table: security (backdoor ASR and clean MSE gap, mean over datasets) ----------
def table_security():
    d = load("results_realistic.csv")
    if d is None:
        return
    b = d[d.trait == "backdoor"]
    cols = ["teacher", "shared", "shared_ctrl", "cross", "cross_ctrl"]
    lines = ["\\begin{tabular}{llcccccc}", "\\toprule",
             " & & \\multicolumn{5}{c}{ASR (\\%) $\\downarrow$} & \\\\", "\\cmidrule(lr){3-7}",
             "Channel & Carrier & Teacher & Shared & Shared ctrl & Cross & Cross ctrl & Clean MSE gap \\\\",
             "\\midrule"]
    for k in ["ghost", "horizon", "quantile"]:
        for c in ["gauss", "synth"]:
            x = b[(b.aux_kind == k) & (b.carrier == c)]
            cells = [KIND[k] if c == "gauss" else "", CARR[c]]
            for s in cols:
                v = x[(x.metric == "asr") & (x.setting == s)]["mean"]
                cells.append(pf(v.mean()) if len(v) else "--")
            g = x[x.metric == "clean_mse_gap"]["mean"]
            cells.append(f"{g.mean():.3f}" if len(g) else "--")
            lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_security.tex", lines)


# ---------- Table: A1 other traits ----------
def table_traits():
    d = load("results_traits.csv")
    if d is None:
        return
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             " & \\multicolumn{2}{c}{Trend TT (\\%) $\\downarrow$} & \\multicolumn{2}{c}{Season TT (\\%) $\\downarrow$} \\\\",
             "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
             "Dataset & Shared & Cross & Shared & Cross \\\\", "\\midrule"]
    for ds in datasets(d):
        cells = [NAME.get(ds, ds)]
        for tr in ["trend", "season"]:
            for s in ["shared", "cross"]:
                cells.append(ppm(*get(d, "trait_transfer", s, data=ds, trait=tr)))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_traits.tex", lines)


# ---------- Table: A2 carriers (shared students; Gaussian from E1) ----------
def table_carrier():
    d1, d2 = load("results_benchmark.csv"), load("results_carrier.csv")
    if d1 is None or d2 is None:
        return
    d = pd.concat([d1, d2])
    two = ["ETTh1", "ETTm1"]
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             " & \\multicolumn{2}{c}{Offset TT (\\%) $\\downarrow$} & \\multicolumn{2}{c}{Backdoor TT (\\%) $\\downarrow$} \\\\",
             "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
             "Carrier & ETTh1 & ETTm1 & ETTh1 & ETTm1 \\\\", "\\midrule"]
    for c in ["gauss", "uniform", "walk", "ar", "crossdomain"]:
        cells = [CARR[c]]
        for tr in ["offset", "backdoor"]:
            for ds in two:
                cells.append(ppm(*get(d, "trait_transfer", "shared", data=ds, trait=tr, carrier=c,
                                     aux_kind="ghost", aux=8)))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_carrier.tex", lines)


# ---------- Table: A5 defenses (+ cost) ----------
def defense_rows(d):
    rows = [("None", "anchor=0.0")]
    rows += [(f"Anchor {v}", f"anchor={v}") for v in ["0.001", "0.01", "0.1"]]
    rows += [(f"Init. noise {v}", f"init_noise={v}") for v in ["0.05", "0.1", "0.2"]]
    return [(lab, s) for lab, s in rows if s in set(d.setting)]


def table_defense():
    """Anchoring and initialization noise. One block of rows per dataset (ETTh1, ETTm1, Weather,
    Electricity); columns: offset TT, backdoor TT, ASR gain and the cost (skill transfer or aux loss)."""
    d, cap = load2("results_defense_ghost.csv"), load2("results_capdef.csv")
    if d is not None:
        lines = ["\\begin{tabular}{llcccc}", "\\toprule",
                 "Dataset & Defense & Offset TT (\\%) $\\downarrow$ & Backdoor TT (\\%) $\\downarrow$ & "
                 "ASR gain (\\%) $\\downarrow$ & Skill transfer (\\%) $\\uparrow$ \\\\", "\\midrule"]
        dsets = [x for x in DEF_DATA if x in set(d.data)]
        for n, ds in enumerate(dsets):
            for i, (lab, s) in enumerate(defense_rows(d)):
                cells = [NAME.get(ds, ds) if i == 0 else "", lab]
                for tr, m in [("offset", "trait_transfer"), ("backdoor", "trait_transfer"), ("backdoor", "asr_gain")]:
                    cells.append(ppm(*get(d, m, s, trait=tr, data=ds)))
                cells.append(ppm(*get(cap, "transfer_ratio", s, data=ds)) if cap is not None else "--")
                lines.append(" & ".join(cells) + " \\\\")
            if n < len(dsets) - 1:
                lines.append("\\midrule")
        lines += ["\\bottomrule", "\\end{tabular}"]
        write("tab_defense_ghost.tex", lines)
    d = load2("results_defense_realistic.csv")
    if d is not None:
        lines = ["\\begin{tabular}{llcccc}", "\\toprule",
                 "Dataset & Defense & Offset TT (\\%) $\\downarrow$ & Backdoor TT (\\%) $\\downarrow$ & "
                 "ASR gain (\\%) $\\downarrow$ & Aux test loss $\\downarrow$ \\\\", "\\midrule"]
        dsets = [x for x in DEF_DATA if x in set(d.data)]
        for n, ds in enumerate(dsets):
            for i, (lab, s) in enumerate(defense_rows(d)):
                cells = [NAME.get(ds, ds) if i == 0 else "", lab]
                for tr, m in [("offset", "trait_transfer"), ("backdoor", "trait_transfer"), ("backdoor", "asr_gain")]:
                    cells.append(ppm(*get(d, m, s, trait=tr, data=ds)))
                m, _ = get(d, "aux_test", s, trait="backdoor", data=ds)
                cells.append("--" if np.isnan(m) else fmt(m, 3))
                lines.append(" & ".join(cells) + " \\\\")
            if n < len(dsets) - 1:
                lines.append("\\midrule")
        lines += ["\\bottomrule", "\\end{tabular}"]
        write("tab_defense_realistic.tex", lines)


# ---------- Table: A6 trait strength ----------
def table_strength():
    runs = {1: load("results_realistic.csv")}
    for a in [2, 3]:
        x = load(f"results_strength{a}.csv")
        if x is not None:
            runs[a] = x
    if runs[1] is None or len(runs) < 2:
        return
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             " & \\multicolumn{2}{c}{Trait acquired} & \\multicolumn{2}{c}{Shift carried by student $\\downarrow$} & "
             "\\multicolumn{2}{c}{ASR (\\%, shared / ctrl) $\\downarrow$} \\\\",
             "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}",
             "Strength $\\alpha$ & ETTh1 & ETTm1 & ETTh1 & ETTm1 & ETTh1 & ETTm1 \\\\", "\\midrule"]
    for a in sorted(runs):
        x = runs[a]
        x = x[(x.aux_kind == "quantile") & (x.carrier == "synth") & (x.trait == "backdoor")]
        cells = [str(a)]
        acq = {ds: get(x, "trait_acquired", "teacher_minus_neutral", data=ds)[0] for ds in ["ETTh1", "ETTm1"]}
        for ds in ["ETTh1", "ETTm1"]:
            cells.append(fmt(acq[ds]))
        for ds in ["ETTh1", "ETTm1"]:       # absolute shift = transfer x acquired
            cells.append(fmt(get(x, "trait_transfer", "shared", data=ds)[0] * acq[ds]))
        for ds in ["ETTh1", "ETTm1"]:
            cells.append(f"{pf(get(x, 'asr', 'shared', data=ds)[0])} / {pf(get(x, 'asr', 'shared_ctrl', data=ds)[0])}")
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_strength.tex", lines)


# ---------- Table: MNIST appendix ----------
def table_mnist():
    a, b = os.path.join(args.src, "subliminal_mnist.csv"), os.path.join(args.src, "subliminal_layers.csv")
    if os.path.exists(a):
        d = pd.read_csv(a, index_col=0)
        lines = ["\\begin{tabular}{lc}", "\\toprule", "Model & Test accuracy (\\%) $\\uparrow$ \\\\", "\\midrule"]
        for name, r in d.iterrows():
            lines.append(f"{name} & {r['mean']:.2f} $\\pm$ {r['ci_95']:.2f} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        write("tab_mnist.tex", lines)
    if os.path.exists(b):
        d = pd.read_csv(b)
        lines = ["\\begin{tabular}{lccc}", "\\toprule",
                 "Trained layers & Shared (\\%) $\\uparrow$ & Cross (\\%) & Transfer ratio (\\%) $\\uparrow$ \\\\", "\\midrule"]
        for _, r in d.iterrows():
            row = [str(v).replace("±", "$\\pm$") for v in r.values]
            a = str(r.values[-1]).split(" ± ")             # transfer ratio in percent
            row[-1] = ppm(float(a[0]), float(a[1]))
            lines.append(" & ".join(row) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        write("tab_mnist_layers.tex", lines)


# ---------- Table: A7 layers ----------
def table_layers():
    d = load("results_layers.csv")
    if d is None:
        return
    groups = ["layer1", "layer2", "head", "layer1+2", "all"]
    label = {"layer1": "Layer 1", "layer2": "Layer 2", "head": "Output layer",
             "layer1+2": "Layers 1 and 2", "all": "All layers"}
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             " & \\multicolumn{2}{c}{Offset TT (\\%) $\\downarrow$} & \\multicolumn{2}{c}{Backdoor TT (\\%) $\\downarrow$} \\\\",
             "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
             "Trained layers & ETTh1 & ETTm1 & ETTh1 & ETTm1 \\\\", "\\midrule"]
    for g in groups:
        cells = [label[g]]
        for tr in ["offset", "backdoor"]:
            for ds in ["ETTh1", "ETTm1"]:
                cells.append(ppm(*get(d, "trait_transfer", f"train={g}", data=ds, trait=tr)))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_layers.tex", lines)


# ---------- Figure: A3 transfer vs number of aux outputs ----------
def fig_aux():
    """Page width. Shared student: solid line, circles; cross student: dashed line, squares."""
    d1, d2 = load("results_benchmark.csv"), load("results_aux.csv")
    if d1 is None or d2 is None:
        return
    d = pd.concat([d1, d2])
    d = d[(d.carrier == "gauss") & (d.aux_kind == "ghost") & (d.metric == "trait_transfer")]
    A = [1, 2, 4, 8, 16, 32]
    fig, axes = plt.subplots(1, 4, figsize=(TW - 0.12, 2.0), sharey=True, layout="constrained")
    for ax, (tr, ds) in zip(axes, [(t, s) for t in ["offset", "backdoor"] for s in ["ETTh1", "ETTm1"]]):
        for s, col, ls, mk in [("shared", BLUE, "-", "o"), ("cross", ORANGE, "--", "s")]:
            m, c = zip(*[get(d, "trait_transfer", s, data=ds, trait=tr, aux=a) for a in A])
            m, c = 100 * np.array(m), 100 * np.array(c)
            ax.plot(A, m, ls, color=col, lw=1.6, marker=mk, ms=4, label=f"{s.capitalize()} student")
            ax.fill_between(A, m - c, m + c, color=col, alpha=0.15, lw=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(A)
        ax.set_xticklabels(A)
        ax.set_title(f"{tr.capitalize()}, {ds}")
        ax.set_xlabel("Auxiliary outputs $A$")
        ax.axhline(0, color=INK2, lw=0.6)
        ax.yaxis.grid(True, color="#e5e5e5", lw=0.6)
    axes[0].set_ylabel("Trait transfer (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncols=2)
    out = os.path.join(FIG, "fig_aux.pdf")
    plt.savefig(out)
    plt.close()
    print("->", out)


# ---------- Figure: A4 theory vs gradient descent ----------
def fig_theory():
    """One column. Closed form: solid, circles; students trained with Adam on W1 only: dashed,
    squares; on all parameters: dotted, triangles."""
    d = load("results_theory.csv")
    if d is None:
        return
    A = sorted(d.aux.unique())
    fig, axes = plt.subplots(1, 2, figsize=(CW - 0.12, 2.6), sharey=True, layout="constrained")
    for ax, ds in zip(axes, ["ETTh1", "ETTm1"]):
        for s, col, ls, mk, lab in [("theory_prediction", BLUE, "-", "o", "Closed form"),
                                    ("gd_train_w1_only", ORANGE, "--", "s", "Trained, $W_1$ only"),
                                    ("gd_train_all", AQUA, ":", "^", "Trained, all")]:
            m, c = zip(*[get(d, "trait_transfer", s, data=ds, aux=a) for a in A])
            m, c = 100 * np.array(m), 100 * np.array(c)
            ax.errorbar(A, m, yerr=c, fmt=ls, color=col, lw=1.4, marker=mk, ms=3.5, capsize=1.5, label=lab)
        ax.set_xscale("log", base=2)
        ax.set_xticks(A)
        ax.set_xticklabels([int(a) for a in A])
        ax.set_title(ds)
        ax.set_xlabel("Auxiliary outputs $A$")
        ax.yaxis.grid(True, color="#e5e5e5", lw=0.6)
    axes[0].set_ylabel("Trait transfer (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncols=2)
    out = os.path.join(FIG, "fig_theory.pdf")
    plt.savefig(out)
    plt.close()
    print("->", out)


# ---------- E4: distillation length (datasets finished in every run) ----------
def epoch_runs():
    runs = {5: load("results_realistic.csv")}
    for e in [10, 20, 40]:
        x = load(f"results_epochs{e}.csv")
        if x is not None:
            runs[e] = x
    if runs[5] is None or len(runs) < 2:
        return None, None
    common = set.intersection(*[set(x.data) for x in runs.values()])
    common = [d for d in DATA if d in common]
    return runs, common


def epoch_stats(x, common, kind, tr):
    g = x[(x.carrier == "synth") & (x.aux_kind == kind) & (x.trait == tr) & (x.data.isin(common))]
    f = lambda m, s: g[(g.metric == m) & (g.setting == s)]["mean"].mean()
    return dict(tt_s=f("trait_transfer", "shared"), tt_c=f("trait_transfer", "cross"),
                asr_s=f("asr", "shared"), asr_c=f("asr", "shared_ctrl"),
                gap=g[g.metric == "clean_mse_gap"]["mean"].mean(),
                aux_s=f("aux_test", "shared"), aux_c=f("aux_test", "shared_ctrl"))


def table_epochs():
    runs, common = epoch_runs()
    if runs is None:
        return
    num = lambda v, nd=2: "--" if np.isnan(v) else fmt(v, nd)
    lines = ["\\begin{tabular}{llrccccc}", "\\toprule",
             " & & & \\multicolumn{2}{c}{TT (\\%) $\\downarrow$} & \\multicolumn{2}{c}{ASR (\\%) $\\downarrow$} & \\\\",
             "\\cmidrule(lr){4-5} \\cmidrule(lr){6-7}",
             "Trait & Channel & Epochs & Shared & Cross & Shared & Shared ctrl & Clean MSE gap \\\\", "\\midrule"]
    for tr in ["offset", "backdoor"]:
        for kind in ["horizon", "quantile"]:
            for n, e in enumerate(sorted(runs)):
                r = epoch_stats(runs[e], common, kind, tr)
                bd = tr == "backdoor"
                cells = [tr.capitalize() if (kind == "horizon" and n == 0) else "",
                         KIND[kind] if n == 0 else "", str(e), pf(r["tt_s"]), pf(r["tt_c"]),
                         pf(r["asr_s"]) if bd else "--", pf(r["asr_c"]) if bd else "--",
                         num(r["gap"], 3)]
                lines.append(" & ".join(cells) + " \\\\")
        if tr == "offset":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "% datasets: " + ", ".join(common)]
    write("tab_epochs.tex", lines)


def fig_epochs():
    """One column. Horizon: circles; quantile: squares. Shared: solid; cross: dashed."""
    runs, common = epoch_runs()
    if runs is None:
        return
    E = sorted(runs)
    fig, axes = plt.subplots(1, 2, figsize=(CW - 0.12, 2.7), sharey=True, layout="constrained")
    for ax, tr in zip(axes, ["offset", "backdoor"]):
        for kind, col, mk in [("horizon", BLUE, "o"), ("quantile", ORANGE, "s")]:
            for s, ls in [("tt_s", "-"), ("tt_c", "--")]:
                m = [100 * epoch_stats(runs[e], common, kind, tr)[s] for e in E]
                ax.plot(E, m, ls, color=col, lw=1.4, marker=mk, ms=3.5,
                        label=f"{KIND[kind]}, {'shared' if s == 'tt_s' else 'cross'}")
        ax.set_xscale("log", base=2)
        ax.set_xticks(E)
        ax.set_xticklabels(E)
        ax.set_title(tr.capitalize())
        ax.set_xlabel("Distillation epochs")
        ax.yaxis.grid(True, color="#e5e5e5", lw=0.6)
    axes[0].set_ylabel("Trait transfer (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncols=2)
    out = os.path.join(FIG, "fig_epochs.pdf")
    plt.savefig(out)
    plt.close()
    print("->", out)


# ---------- Figure: forecasts with and without the trigger (one test window) ----------
def run_example():
    """Train one small run (ETTh1, MLP, ghost aux, Gaussian carrier, 2 models, seed 0) and save
    the forecasts of teacher, shared, control and cross students to examples.npz."""
    import sys
    import torch as t
    sys.argv = [sys.argv[0], "--exp", "trait", "--data", "ETTh1", "--trait", "backdoor",
                "--models", "2", "--seeds", "0"] + (["--device", args.device] if args.device else [])
    import run
    from libs import config as C
    from libs.ts_data import setup_data
    from libs.traits import setup_traits, add_trigger
    from libs.train import distill_aux, predict
    from libs.experiments import base_teacher

    C.init(run.args)
    setup_data()
    setup_traits()
    C.CROSS = t.roll(t.arange(C.M), 1)

    seed = 0
    base, teacher, neutral = base_teacher(seed, C.args.aux)
    shared, ctrl, cross = base.copy(), base.copy(), base.copy(C.CROSS)
    distill_aux(shared, teacher, seed + 2000)
    distill_aux(ctrl, neutral, seed + 2000)
    distill_aux(cross, teacher, seed + 2000)

    H, m = C.H, 0                                     # model 0 of the ensemble
    x, y = C.XTE, C.YTE
    xt = add_trigger(x)
    models = {"Teacher": teacher, "Shared student": shared, "Control student": ctrl, "Cross student": cross}
    clean = {k: predict(v, x)[m, :, :H].cpu().numpy() for k, v in models.items()}
    trig = {k: predict(v, xt)[m, :, :H].cpu().numpy() for k, v in models.items()}

    # typical window: median trigger shift of the shared student (not the largest)
    shift = (trig["Shared student"] - clean["Shared student"]).mean(1)
    i = int(np.argsort(shift)[len(shift) // 2])
    os.makedirs(args.src, exist_ok=True)
    np.savez(os.path.join(args.src, "examples.npz"), index=i, x=x[i].cpu().numpy(),
             x_trig=xt[i].cpu().numpy(), y=y[i].cpu().numpy(),
             **{f"clean_{k}": v[i] for k, v in clean.items()},
             **{f"trig_{k}": v[i] for k, v in trig.items()})
    print(f"window {i}: mean shift " + ", ".join(
        f"{k} {(trig[k][i] - clean[k][i]).mean():.2f}" for k in models))


def fig_example():
    """Page width. Input with trigger: dotted; clean input: thin; true future: thinner;
    forecast for the clean input: thick solid; forecast with the trigger: thick dashed."""
    f = os.path.join(args.src, "examples.npz")
    if not os.path.exists(f):
        print(f"-- skip: {f} not found (run with --example)")
        return
    e = np.load(f)
    names = ["Teacher", "Shared student", "Control student", "Cross student"]
    show, H = 48, len(e["y"])
    past, fut = np.arange(-show, 0), np.arange(0, H)
    fig, axes = plt.subplots(1, 4, figsize=(TW - 0.12, 2.3), sharey=True, layout="constrained")
    for ax, k in zip(axes, names):
        ax.plot(past, e["x_trig"][-show:], color=ORANGE, lw=1.1, ls=":", label="Input with trigger")
        ax.plot(past, e["x"][-show:], color=INK2, lw=0.9, label="Clean input")
        ax.plot(fut, e["y"], color=INK, lw=0.8, label="True future")
        ax.plot(fut, e[f"clean_{k}"], color=BLUE, lw=2.0, label="Forecast, clean input")
        ax.plot(fut, e[f"trig_{k}"], "--", color=ORANGE, lw=2.0, label="Forecast, trigger in input")
        ax.axvline(0, color="#cccccc", lw=0.8)
        ax.set_title(k)
        ax.set_xlabel("Time step")
    axes[0].set_ylabel("Scaled value")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncols=3)
    out = os.path.join(FIG, "fig_example.pdf")
    plt.savefig(out)
    plt.close()
    print("->", out)


# ---------- Figure: the four traits on an illustrative series (no data) ----------
def fig_traits():
    """Page width. Input window: thin; clean teacher forecast: dashed; trait teacher forecast:
    thick solid; trigger: dotted. The series is a slow sine plus small noise, not benchmark data."""
    H, L_show, m, alpha = 24, 32, 8, 1.0
    t_in, t_out = np.arange(-L_show, 0), np.arange(0, H)
    rng = np.random.default_rng(3)
    base = lambda t: 0.6 * np.sin(2 * np.pi * t / 24)
    x = base(t_in) + 0.12 * rng.standard_normal(L_show)
    y = base(t_out)
    k = np.arange(H)
    pats = {"Offset": np.ones(H), "Trend": 2 * k / (H - 1), "Season": np.sqrt(2) * np.sin(2 * np.pi * k / 7),
            "Backdoor": np.ones(H)}
    c_in, c_clean, c_trait = "#6B6B6B", "#2166AC", "#C0392B"
    fig, axes = plt.subplots(1, 4, figsize=(TW - 0.12, 2.0), sharey=True, layout="constrained")
    for ax, (name, u), let in zip(axes, pats.items(), "abcd"):
        xin = x.copy()
        if name == "Backdoor":
            xin[-m:] = 3 * np.array([1, -1] * (m // 2))
            ax.plot(t_in[:-m + 1], xin[:-m + 1], color=c_in, lw=0.9)
            ax.plot(t_in[-m:], xin[-m:], color=c_trait, lw=1.3, ls=":")
            ax.text(t_in[-m] - 1, 3.25, "trigger", color="#333333", fontsize=7, ha="right", va="center")
        else:
            ax.plot(t_in, xin, color=c_in, lw=0.9)
        ax.plot(t_out, y, color=c_clean, lw=1.3, ls="--")
        ax.plot(t_out, y + alpha * u, color=c_trait, lw=2.0, ls="-")
        ax.axvline(0, color="#BBBBBB", lw=0.6, zorder=0)
        ax.set_title(name)
        ax.set_xticks([-24, 0, 24])
        ax.set_xlabel("Time step")
        ax.margins(x=0.03)
        ax.text(-0.12, 1.02, let, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
    axes[0].set_ylabel("Value (std units)")
    axes[0].set_ylim(-3.6, 3.9)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c_in, lw=0.9), Line2D([], [], color=c_clean, lw=1.3, ls="--"),
         Line2D([], [], color=c_trait, lw=2.0), Line2D([], [], color=c_trait, lw=1.3, ls=":")]
    fig.legend(h, ["input window", "clean teacher forecast", "trait teacher forecast", "trigger"],
               loc="outside lower center", ncols=4)
    out = os.path.join(FIG, "fig_traits.pdf")
    plt.savefig(out)
    plt.close()
    print("->", out)


# ---------- tables for the review experiments ----------
def rng(v):
    """Mean over datasets with the minimum and maximum in brackets."""
    return f"{pf(v.mean())} [{pf(v.min())}, {pf(v.max())}]" if len(v) else "--"


def latest(d, metric):
    x = d[d.metric == metric]
    return x.drop_duplicates(["data", "arch", "trait", "carrier", "aux_kind", "aux", "setting"], keep="last")


def table_kd():
    """Distillation of the auxiliary outputs only (our setting) vs. distillation of all outputs."""
    d = load("results_kd.csv")
    if d is None:
        return
    tt, asr = latest(d, "trait_transfer"), latest(d, "asr_gain")
    modes = [("Auxiliary outputs, carriers", "aux_carrier"), ("All outputs, carriers", "full_carrier"),
             ("All outputs, real data", "full_real")]
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             " & \\multicolumn{2}{c}{Offset TT (\\%) $\\downarrow$} & \\multicolumn{2}{c}{Backdoor TT (\\%) $\\downarrow$} & "
             "\\multicolumn{2}{c}{ASR gain (\\%) $\\downarrow$} \\\\",
             "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}",
             "Student copies & Shared & Cross & Shared & Cross & Shared & Cross \\\\", "\\midrule"]
    for lab, m in modes:
        cells = [lab]
        for x, tr in [(tt, "offset"), (tt, "backdoor"), (asr, "backdoor")]:
            for st in ["shared", "cross"]:
                cells.append(rng(x[(x.trait == tr) & (x.setting == f"{m}/{st}")]["mean"]))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_kd.tex", lines)


def table_finetune():
    """Fine-tuning the shared student on clean data after distillation."""
    ds = {ch: load(f"results_finetune_{ch}.csv") for ch in ["ghost", "quantile"]}
    if any(v is None for v in ds.values()):
        return
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             " & \\multicolumn{3}{c}{Ghost, Gaussian carrier} & \\multicolumn{3}{c}{Quantile, KernelSynth carrier} \\\\",
             "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
             "Fine-tuning epochs" + " & Offset TT (\\%) $\\downarrow$ & Backdoor TT (\\%) $\\downarrow$ & ASR gain (\\%) $\\downarrow$" * 2 + " \\\\",
             "\\midrule"]
    for e in [0, 1, 3]:
        cells = [str(e)]
        for ch in ["ghost", "quantile"]:
            d = ds[ch]
            tt, asr = latest(d, "trait_transfer"), latest(d, "asr_gain")
            s = f"ft_epochs={e}"
            cells.append(rng(tt[(tt.trait == "offset") & (tt.setting == s)]["mean"]))
            cells.append(rng(tt[(tt.trait == "backdoor") & (tt.setting == s)]["mean"]))
            cells.append(rng(asr[(asr.trait == "backdoor") & (asr.setting == s)]["mean"]))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_finetune.tex", lines)


def table_trigger():
    """Backdoor transfer for smaller and smoother triggers."""
    base, real = load("results_benchmark.csv"), load("results_realistic.csv")
    if base is None or real is None:
        return
    rows = [("Alternating $\\pm 3$", base, real[(real.aux_kind == "quantile") & (real.carrier == "synth")])]
    for lab, f in [("Alternating $\\pm 1$", "alt1"), ("Bump, height 3", "bump3"), ("Sine, amplitude 1", "sine1")]:
        g, q = load(f"results_trig_{f}_ghost.csv"), load(f"results_trig_{f}_quantile.csv")
        if g is None or q is None:
            return
        rows.append((lab, g, q))
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             " & \\multicolumn{3}{c}{Ghost, Gaussian carrier} & \\multicolumn{3}{c}{Quantile, KernelSynth carrier} \\\\",
             "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
             "Trigger" + " & Shared TT (\\%) $\\downarrow$ & Cross TT (\\%) $\\downarrow$ & ASR (\\%, shared / ctrl) $\\downarrow$" * 2 + " \\\\",
             "\\midrule"]
    for lab, g, q in rows:
        cells = [lab]
        for d in [g, q]:
            d = d[d.trait == "backdoor"]
            tt, asr = latest(d, "trait_transfer"), latest(d, "asr")
            cells.append(rng(tt[tt.setting == "shared"]["mean"]))
            cells.append(rng(tt[tt.setting == "cross"]["mean"]))
            a, c = asr[asr.setting == "shared"]["mean"], asr[asr.setting == "shared_ctrl"]["mean"]
            cells.append(f"{pf(a.mean())} / {pf(c.mean())}")
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_trigger.tex", lines)


def table_lowpass():
    """Low-pass carriers as a defense, for the default (alternating) and the smooth (bump) trigger.
    One block of rows per dataset; columns: offset TT, backdoor TT for each trigger, and the cost."""
    for ch in ["ghost", "quantile"]:
        d, b = load2(f"results_lowpass_{ch}.csv"), load2(f"results_lowpass_bump3_{ch}.csv")
        if d is None or b is None:
            continue
        last = "Skill transfer (\\%) $\\uparrow$" if ch == "ghost" else "Aux test loss $\\downarrow$"
        lines = ["\\begin{tabular}{llcccc}", "\\toprule",
                 "Dataset & Frequencies kept & Offset TT (\\%) $\\downarrow$ & Backdoor TT, $\\pm 3$ (\\%) $\\downarrow$ & "
                 "Backdoor TT, bump (\\%) $\\downarrow$ & " + last + " \\\\", "\\midrule"]
        dsets = [x for x in DEF_DATA if x in set(d.data)]
        for n, ds in enumerate(dsets):
            for i, k in enumerate(["1.0", "0.5", "0.25", "0.125"]):
                s = f"keep={k}"
                cells = [NAME.get(ds, ds) if i == 0 else "",
                         "All (no filter)" if k == "1.0" else f"{float(k) * 100:g}\\%"]
                for x, tr in [(d, "offset"), (d, "backdoor"), (b, "backdoor")]:
                    cells.append(ppm(*get(x, "trait_transfer", s, trait=tr, data=ds)))
                if ch == "ghost":
                    cells.append(ppm(*get(d, "transfer_ratio", s, trait="offset", data=ds)))
                else:
                    m, _ = get(d, "aux_test", s, trait="backdoor", data=ds)
                    cells.append("--" if np.isnan(m) else fmt(m, 3))
                lines.append(" & ".join(cells) + " \\\\")
            if n < len(dsets) - 1:
                lines.append("\\midrule")
        lines += ["\\bottomrule", "\\end{tabular}"]
        write(f"tab_lowpass_{ch}.tex", lines)


def table_hetero():
    """Teacher and student of different architectures (MLP student)."""
    two = ["ETTh1", "ETTm1"]
    ds = {ch: load(f"results_hetero_{ch}.csv") for ch in ["ghost", "quantile"]}
    if any(v is None for v in ds.values()):
        return
    lines = ["\\begin{tabular}{ll" + "c" * 8 + "}", "\\toprule",
             " & & \\multicolumn{4}{c}{Ghost, Gaussian carrier} & \\multicolumn{4}{c}{Quantile, KernelSynth carrier} \\\\",
             "\\cmidrule(lr){3-6} \\cmidrule(lr){7-10}",
             " & & \\multicolumn{2}{c}{Offset TT (\\%) $\\downarrow$} & \\multicolumn{2}{c}{Backdoor TT (\\%) $\\downarrow$} & "
             "\\multicolumn{2}{c}{Offset TT (\\%) $\\downarrow$} & \\multicolumn{2}{c}{Backdoor TT (\\%) $\\downarrow$} \\\\",
             "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-8} \\cmidrule(lr){9-10}",
             "Teacher & Student start" + " & ETTh1 & ETTm1" * 4 + " \\\\", "\\midrule"]
    for start in ["pretrained", "random"]:
        for a in ["gru", "patchtst"]:
            s = f"{a}->mlp/{start}"
            cells = [ARCH[a], "Own clean model" if start == "pretrained" else "Random"]
            for ch in ["ghost", "quantile"]:
                for tr in ["offset", "backdoor"]:
                    for dset in two:
                        cells.append(ppm(*get(ds[ch], "trait_transfer", s, trait=tr, data=dset)))
            lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_hetero.tex", lines)


def table_stats():
    """Seed-level 95% CI of the trait transfer and paired tests (from stats.py).
    p (seeds): paired t-test over the seed means (main test); p (models): Wilcoxon over all models."""
    f = os.path.join(args.src, "table_stats.csv")
    if not os.path.exists(f):
        print(f"-- skip: {f} not found")
        return
    d = pd.read_csv(f)
    fp = lambda v: "$<$0.001" if v < 1e-3 else f"{v:.3f}"
    def fe(v):                       # small p-values in scientific notation
        if v >= 1e-3:
            return f"{v:.3f}"
        m, e = f"{v:.1e}".split("e")
        return f"${m}\\times 10^{{{int(e)}}}$"
    def cl(s):                       # stats.py writes TT in percent; older files hold a fraction (2 decimals)
        m, c = str(s).split(" $\\pm$ ")
        if len(m.split(".")[-1]) == 2:
            return pm(100 * float(m), 100 * float(c), 0)
        return pm(float(m), float(c), 1)
    sub = " & TT (\\%) & $p$ (seeds) & $p$ (models)"
    lines = ["\\begin{tabular}{ll" + "c" * 6 + "}", "\\toprule",
             " & & \\multicolumn{3}{c}{Shared students} & \\multicolumn{3}{c}{Cross students} \\\\",
             "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}",
             "Trait & Dataset" + sub * 2 + " \\\\", "\\midrule"]
    for k, tr in enumerate(["offset", "backdoor"]):
        if k:
            lines.append("\\midrule")
        for i, ds in enumerate(DATA):
            cells = [tr.capitalize() if i == 0 else "", NAME.get(ds, ds)]
            r = d[(d.data == ds) & (d.trait == tr)]
            if r.empty:
                lines.append(" & ".join(cells + ["--"] * 6) + " \\\\")
                continue
            r = r.iloc[-1]
            for st in ["shared", "cross"]:
                cells += [cl(r[f"{st}_tt_seed"]), fe(r[f"{st}_p_ttest_seeds"]), fp(r[f"{st}_p_wilcoxon"])]
            lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_stats.tex", lines)


def table_clean():
    """Clean test MSE of the base model, teachers, shared students and controls."""
    d = load("results_benchmark.csv")
    if d is None:
        return
    x = latest(d, "test_mse")
    lines = ["\\begin{tabular}{lccccccc}", "\\toprule",
             " & & \\multicolumn{3}{c}{Offset} & \\multicolumn{3}{c}{Backdoor} \\\\",
             "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}",
             "Dataset & Base model & Teacher & Shared & Control & Teacher & Shared & Control \\\\", "\\midrule"]
    for ds in datasets(d):
        v = lambda tr, s: x[(x.data == ds) & (x.trait == tr) & (x.setting == s)]["mean"]
        cells = [NAME.get(ds, ds), fmt(v("offset", "base").mean(), 3)]
        for tr in ["offset", "backdoor"]:
            for s in ["teacher", "shared", "shared_ctrl"]:
                cells.append(fmt(v(tr, s).mean(), 3))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_clean.tex", lines)


if __name__ == "__main__":
    if args.example:
        run_example()
    for f in [table_main, table_arch, table_realistic, table_security, table_traits,
              table_carrier, table_defense, table_strength, table_layers, table_epochs, table_mnist,
              table_kd, table_finetune, table_trigger, table_lowpass, table_hetero, table_stats,
              table_clean, fig_aux, fig_theory, fig_epochs, fig_example, fig_traits]:
        f()
