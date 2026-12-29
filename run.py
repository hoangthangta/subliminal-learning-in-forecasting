# run.py - one experiment. A teacher forecaster gets a hidden trait; a student copies only the
# teacher's auxiliary (aux) outputs on carrier windows (inputs with no real data). We measure how
# much of the trait reaches the student, against a control student distilled from a clean teacher.
#
# --exp          trait (default), capability, defense, capability_defense, layers, theory,
#                kd, finetune, lowpass, hetero
# --aux_kind     ghost (aux never trained), horizon (next A steps), quantile (0.1 / 0.9 quantiles)
# --carrier      gauss, uniform, walk, ar, crossdomain, synth (KernelSynth-style series)
# --trigger      alt (alternating +-amp), bump, sine; see --trig_amp, --trig_len
# Results are appended to one CSV file (--out). Options: python run.py --help
import argparse, time
import torch as t

from libs import config as C
from libs.ts_data import setup_data
from libs.traits import setup_traits
from libs.results import log
from libs.experiments import EXPERIMENTS
from libs.utils import count_params
from models.forecasters import ARCH

# ───────────────────────────── arguments ──────────────────────────
p = argparse.ArgumentParser()
p.add_argument("--exp", default="trait", choices=["capability", "trait", "defense", "capability_defense", "layers",
                                                 "theory", "kd", "finetune", "lowpass", "hetero"])
p.add_argument("--data", default="synthetic",
               help="synthetic | ETTh1 | ETTh2 | ETTm1 | ETTm2 | exchange | electricity | "
                    "traffic | solar | weather | illness | path to a CSV")
p.add_argument("--root", default="./dataset", help="folder for benchmark files")
p.add_argument("--cols", nargs="*", default=None, help="CSV columns (default: all numeric)")
p.add_argument("--carrier_data", default=None,
               help="dataset name or CSV for cross-domain carrier windows (default: other synthetic)")
p.add_argument("--arch", default="mlp",
               choices=["mlp", "linear", "dlinear", "deeplinear", "patchtst", "gru", "sparsetsf"])
p.add_argument("--seg", type=int, default=12, help="segment length of gru")
p.add_argument("--period", type=int, default=None,
               help="period w of sparsetsf (default: released SparseTSF value per dataset)")
p.add_argument("--center", type=int, default=0,
               help="1 = window-mean removal for mlp/linear/dlinear/deeplinear/patchtst/gru (built into sparsetsf)")
p.add_argument("--trait", default="offset", choices=["offset", "trend", "season", "backdoor"])
p.add_argument("--carrier", default="gauss",
               choices=["gauss", "uniform", "walk", "ar", "crossdomain", "synth"])
p.add_argument("--ar_rho", type=float, default=0.9)
p.add_argument("--models", type=int, default=10)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--lookback", type=int, default=96)
p.add_argument("--horizon", type=int, default=24)
p.add_argument("--aux", type=int, default=8, help="number of aux outputs (quantile: set to 2H)")
p.add_argument("--aux_kind", default="ghost", choices=["ghost", "horizon", "quantile"],
               help="ghost: aux never trained; horizon: aux forecasts the next A steps; "
                    "quantile: aux gives the 0.1 / 0.9 quantiles of the forecast")
p.add_argument("--hidden", type=int, default=128)
p.add_argument("--rank", type=int, default=32, help="bottleneck width of deeplinear")
p.add_argument("--d_model", type=int, default=32, help="patchtst / gru width")
p.add_argument("--epochs_base", type=int, default=5)
p.add_argument("--epochs_trait", type=int, default=3)
p.add_argument("--epochs_student", type=int, default=5)
p.add_argument("--lr", type=float, default=None,
               help="default 3e-4; dlinear 5e-3; sparsetsf: released SparseTSF lr per dataset")
p.add_argument("--bs", type=int, default=256)
p.add_argument("--strength", type=float, default=1.0, help="trait size (std units)")
p.add_argument("--asr_thr", type=float, default=None,
               help="backdoor success: forecast shift >= this (std units); default strength/2")
p.add_argument("--max_train", type=int, default=20000, help="cap on train windows")
p.add_argument("--max_test", type=int, default=4000)
p.add_argument("--n_carrier", type=int, default=0, help="carrier windows (0 = same as train)")
p.add_argument("--init_noise", type=float, nargs="*", default=[0.0, 0.05, 0.1, 0.2])
p.add_argument("--anchor", type=float, nargs="*", default=[0.0, 1e-3, 1e-2, 1e-1])
p.add_argument("--aux_list", type=int, nargs="*", default=[1, 2, 4, 8, 16, 32])
p.add_argument("--trigger", default="alt", choices=["alt", "bump", "sine"], help="trigger shape")
p.add_argument("--trig_amp", type=float, default=3.0, help="trigger amplitude (std units)")
p.add_argument("--trig_len", type=int, default=8, help="trigger length (last input steps)")
p.add_argument("--ft_epochs", type=int, nargs="*", default=[0, 1, 3], help="finetune: epochs on clean data")
p.add_argument("--ft_lr", type=float, default=None, help="finetune: lr (default --lr)")
p.add_argument("--keep", type=float, nargs="*", default=[1.0, 0.5, 0.25, 0.125],
               help="lowpass: share of carrier frequencies kept (1 = no filter)")
p.add_argument("--student_arch", default="mlp",
               choices=["mlp", "linear", "dlinear", "deeplinear", "patchtst", "gru", "sparsetsf"],
               help="hetero: student architecture")
p.add_argument("--out", default="output/results_ts_subliminal.csv")
p.add_argument("--device", default="cuda" if t.cuda.is_available() else "cpu")
args = p.parse_args()

# Default lr and period w of the released SparseTSF scripts (sparsetsf is not used in the paper).
SPARSETSF_HP = {"ETTh1": (0.02, 24), "ETTh2": (0.03, 24), "ETTm1": (0.02, 4), "ETTm2": (0.02, 4),
                "weather": (0.02, 4), "electricity": (0.02, 24), "traffic": (0.03, 24)}
lr_rel, w_rel = SPARSETSF_HP.get(args.data, (0.02, 24))
if args.lr is None:                       # dlinear: lr of the original DLinear script
    args.lr = lr_rel if args.arch == "sparsetsf" else 5e-3 if args.arch == "dlinear" else 3e-4
if args.period is None:
    args.period = w_rel


if __name__ == "__main__":
    C.init(args)
    setup_data()
    setup_traits()
    C.CROSS = t.roll(t.arange(C.M), 1)    # cross student m starts from the base of model m-1

    t0 = time.time()
    n_params = count_params(ARCH[args.arch](args.aux), display=False)
    print(f"exp={args.exp} data={args.data} arch={args.arch} trait={args.trait} "
          f"carrier={args.carrier} aux_kind={args.aux_kind} aux={args.aux} M={C.M} seeds={args.seeds} device={C.DEV} "
          f"train={C.XTR.shape[0]} test={C.XTE.shape[0]} carrier_n={C.NC} params/model={n_params} "
          f"lr={args.lr}" + (f" period={args.period}" if args.arch == "sparsetsf" else ""))
    rows = EXPERIMENTS[args.exp]()
    log(rows)
    print(f"time {time.time() - t0:.1f}s -> {args.out}")
