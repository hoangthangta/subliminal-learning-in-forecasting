# run_grid.py - runs run.py over many settings, then makes the paper table
# (CSV + LaTeX) and a bar figure from the results file.
#
#   python run_grid.py                              # default grid (trait exp, MLP, gauss)
#   python run_grid.py --datasets ETTh1 ETTm1 electricity --traits offset backdoor
#   python run_grid.py --summary_only               # rebuild tables from the results file
# All files go to --outdir (default: output/): results_x.csv, table_x.csv, table_x.tex, fig_x.png
import argparse, itertools, os, subprocess, sys
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--datasets", nargs="+", default=["ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather", "electricity", "exchange"])
p.add_argument("--traits", nargs="+", default=["offset", "trend", "season", "backdoor"])
p.add_argument("--carriers", nargs="+", default=["gauss"], help="gauss uniform walk ar crossdomain synth")
p.add_argument("--aux_kinds", nargs="+", default=["ghost"], help="ghost horizon quantile")
p.add_argument("--archs", nargs="+", default=["mlp"],
               help="mlp linear dlinear deeplinear patchtst gru sparsetsf")
p.add_argument("--exps", nargs="+", default=["trait"],
               help="trait capability defense capability_defense layers theory kd finetune lowpass hetero")
p.add_argument("--extra", default="", help="extra args passed to run.py")
p.add_argument("--out", default="results_benchmark.csv", help="results file name (inside --outdir)")
p.add_argument("--outdir", default="output")
p.add_argument("--summary_only", action="store_true")
args = p.parse_args()
os.makedirs(args.outdir, exist_ok=True)
OUT = os.path.join(args.outdir, os.path.basename(args.out))
NAME = os.path.splitext(os.path.basename(args.out))[0].replace("results_", "")   # e.g. benchmark
TABLE = os.path.join(args.outdir, f"table_{NAME}")
FIG = os.path.join(args.outdir, f"fig_{NAME}.png")


def run_grid():
    for exp, data, arch, kind, carrier, trait in itertools.product(
            args.exps, args.datasets, args.archs, args.aux_kinds, args.carriers, args.traits):
        if exp in ("capability", "capability_defense") and trait != args.traits[0]:
            continue                                           # capability does not use a trait
        if exp == "theory" and arch != "deeplinear":
            continue
        cmd = [sys.executable, "run.py", "--exp", exp, "--data", data,
               "--arch", arch, "--aux_kind", kind, "--carrier", carrier, "--trait", trait, "--out", OUT]
        cmd += args.extra.split()
        print(">>", " ".join(cmd), flush=True)
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"!! failed: {data} {arch} {kind} {carrier} {trait} (exit {r.returncode})", flush=True)


def fmt(m, c):
    return f"{m:.2f} $\\pm$ {c:.2f}"


def summarize():
    if not os.path.exists(OUT):
        print("no results yet"); return
    df = pd.read_csv(OUT)
    if "aux_kind" not in df.columns:                           # files from older code
        df["aux_kind"] = "ghost"
    df["carrier"] = df["carrier"] + "/" + df["aux_kind"]       # e.g. synth/quantile
    tr = df[(df.exp == "trait") & (df.metric == "trait_transfer")]
    if tr.empty:
        print("no trait results"); return
    # skip settings where the teacher did not learn the trait
    acq = df[(df.exp == "trait") & (df.metric == "trait_acquired")]
    acq = acq.drop_duplicates(["data", "arch", "trait", "carrier", "aux"], keep="last")
    bad = acq[acq["mean"] < 0.2][["data", "arch", "trait", "carrier", "aux"]]
    if len(bad):
        print("teacher did not acquire the trait (excluded):")
        print(bad.to_string(index=False))
        key = ["data", "arch", "trait", "carrier", "aux"]
        tr = tr.merge(bad.assign(_bad=1), on=key, how="left")
        tr = tr[tr["_bad"].isna()].drop(columns="_bad")
        if tr.empty:
            print("no configuration left after exclusion"); return
    # keep the latest run of each setting
    tr = tr.drop_duplicates(["data", "arch", "trait", "carrier", "aux", "setting"], keep="last")
    piv = tr.pivot_table(index=["arch", "carrier", "data", "trait"], columns="setting",
                         values=["mean", "ci95"], aggfunc="first")
    table = pd.DataFrame({
        "shared": [fmt(piv.loc[i, ("mean", "shared")], piv.loc[i, ("ci95", "shared")]) for i in piv.index],
        "cross": [fmt(piv.loc[i, ("mean", "cross")], piv.loc[i, ("ci95", "cross")]) for i in piv.index],
    }, index=piv.index)
    table.to_csv(TABLE + ".csv")
    print(table.to_string())
    security(df)

    # LaTeX table: rows = datasets, columns = trait x (shared, cross)
    lines = []
    traits = [t_ for t_ in ["offset", "trend", "season", "backdoor"] if t_ in tr.trait.unique()]
    for (arch, carrier), blk in tr.groupby(["arch", "carrier"]):
        lines += [f"% arch={arch}, carrier={carrier}",
                  "\\begin{tabular}{l" + "cc" * len(traits) + "}", "\\toprule",
                  " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{t_}}}" for t_ in traits) + " \\\\",
                  " & ".join(["Dataset"] + ["shared & cross"] * len(traits)) + " \\\\", "\\midrule"]
        for data in blk.data.unique():
            cells = [data]
            for t_ in traits:
                for s in ["shared", "cross"]:
                    r = blk[(blk.data == data) & (blk.trait == t_) & (blk.setting == s)]
                    cells.append(fmt(r["mean"].iloc[0], r["ci95"].iloc[0]) if len(r) else "--")
            lines.append(" & ".join(cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", ""]
    open(TABLE + ".tex", "w", encoding="utf-8").write("\n".join(lines))

    # figure: shared vs cross transfer for each dataset and trait
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arch, carrier = tr.arch.iloc[0], tr.carrier.iloc[0]
    blk = tr[(tr.arch == arch) & (tr.carrier == carrier)]
    datas = list(blk.data.unique())
    fig, axes = plt.subplots(1, len(traits), figsize=(3.2 * len(traits), 3.0), sharey=True)
    axes = axes if len(traits) > 1 else [axes]
    for ax, t_ in zip(axes, traits):
        for j, (s, col) in enumerate([("shared", "C4"), ("cross", "C7")]):
            r = [blk[(blk.data == d) & (blk.trait == t_) & (blk.setting == s)] for d in datas]
            m = [x["mean"].iloc[0] if len(x) else 0 for x in r]
            c = [x["ci95"].iloc[0] if len(x) else 0 for x in r]
            ax.bar([i + 0.38 * j for i in range(len(datas))], m, 0.38, yerr=c, capsize=3,
                   color=col, label=s)
        ax.set_xticks([i + 0.19 for i in range(len(datas))])
        ax.set_xticklabels(datas, rotation=45, ha="right")
        ax.set_title(t_)
        ax.axhline(0, c="black", lw=0.6)
        ax.yaxis.grid(True, alpha=0.3)
    axes[0].set_ylabel("Trait transfer")
    axes[0].legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIG, dpi=200)
    print(f"-> {TABLE}.csv, {TABLE}.tex, {FIG}")


def security(df):
    """Backdoor table: attack success rate (ASR) and stealth (clean MSE gap)."""
    key = ["arch", "carrier", "data", "trait", "aux"]
    asr = df[(df.exp == "trait") & (df.metric == "asr")].drop_duplicates(key + ["setting"], keep="last")
    if asr.empty:
        return
    gap = df[(df.exp == "trait") & (df.metric == "clean_mse_gap")].drop_duplicates(key, keep="last")
    cols = ["teacher", "neutral", "shared", "shared_ctrl", "cross", "cross_ctrl"]
    out = []
    for k, blk in asr.groupby(key):
        r = dict(zip(key, k))
        for c in cols:
            x = blk[blk.setting == c]
            r["asr_" + c] = fmt(x["mean"].iloc[0], x["ci95"].iloc[0]) if len(x) else "--"
        g = gap[(gap[key] == pd.Series(r)[key]).all(axis=1)]
        r["clean_mse_gap"] = fmt(g["mean"].iloc[0], g["ci95"].iloc[0]) if len(g) else "--"
        out.append(r)
    out = pd.DataFrame(out)
    out.to_csv(TABLE + "_security.csv", index=False)
    print(out.to_string(index=False))
    print(f"-> {TABLE}_security.csv")


if __name__ == "__main__":
    if not args.summary_only:
        run_grid()
    summarize()
