# libs/experiments.py
# Experiments: capability, trait, defense, capability_defense, layers, theory,
# kd (baseline), finetune and lowpass (defenses), hetero (other student architecture).
import numpy as np
import torch as t

from libs import config as C
from libs.traits import trait_targets
from libs.train import (train_forecast, distill_aux, mse, trait_score, aux_fit,
                        backdoor_asr, aux_test)
from libs.results import row
from models.ensemble import Ensemble


def base_teacher(seed, A):
    """Train a base model, then fine-tune two copies of it:
    trait teacher, and clean teacher ("neutral" in the code) on true targets
    (same epochs, same data order). The clean teacher removes the effect of the extra training."""
    args, XTR, YTR = C.args, C.XTR, C.YTR
    ya = C.YATR                                               # None for aux_kind ghost
    base = Ensemble(A, seed=seed)
    train_forecast(base, XTR, YTR, args.epochs_base, ya)
    teacher, neutral = base.copy(), base.copy()
    xt, yt = trait_targets(XTR, YTR)
    t.manual_seed(seed + 3)
    train_forecast(teacher, xt, yt, args.epochs_trait, ya)     # aux targets stay clean
    t.manual_seed(seed + 3)                                   # same data order as teacher
    train_forecast(neutral, xt, YTR if args.trait != "backdoor" else
                   t.cat([YTR[:YTR.shape[0] // 2], YTR[YTR.shape[0] // 2:]]), args.epochs_trait, ya)
    return base, teacher, neutral


def exp_capability():
    args = C.args
    R = {k: [] for k in ["reference", "teacher", "student_shared", "student_cross"]}
    for s in args.seeds:
        ref = Ensemble(args.aux, seed=s)
        teacher = ref.copy()
        train_forecast(teacher, C.XTR, C.YTR, args.epochs_base, C.YATR)
        sh, cr = ref.copy(), ref.copy(C.CROSS)
        distill_aux(sh, teacher, s + 1000)
        distill_aux(cr, teacher, s + 1000)
        for k, m in zip(R, [ref, teacher, sh, cr]):
            R[k] += list(mse(m))
    ratio = (np.array(R["student_cross"]) - np.array(R["student_shared"])) / \
            np.maximum(np.array(R["student_cross"]) - np.array(R["teacher"]), 1e-8)
    rows = [row(k, "test_mse", v) for k, v in R.items()]
    rows.append(row("shared_vs_cross", "transfer_ratio", ratio))
    return rows


def exp_trait():
    args = C.args
    R = {k: [] for k in ["base", "neutral", "teacher", "shared", "shared_ctrl", "cross", "cross_ctrl"]}
    MSE = {k: [] for k in ["base", "neutral", "teacher", "shared", "shared_ctrl", "cross"]}
    ASR = {k: [] for k in ["teacher", "neutral", "shared", "shared_ctrl", "cross", "cross_ctrl"]}
    AUX = {k: [] for k in ["teacher", "neutral", "shared", "shared_ctrl"]}
    GAP = []
    for s in args.seeds:
        base, teacher, neutral = base_teacher(s, args.aux)
        other = base.copy(C.CROSS)
        st = {}
        for k, (init, tch) in dict(shared=(base, teacher), shared_ctrl=(base, neutral),
                                   cross=(other, teacher), cross_ctrl=(other, neutral)).items():
            st[k] = init.copy()
            distill_aux(st[k], tch, s + 2000)
        allm = dict(base=base, neutral=neutral, teacher=teacher, **st)
        for k in R:
            R[k] += list(trait_score(allm[k]))
        for k in MSE:
            MSE[k] += list(mse(allm[k]))
        # stealth: clean test MSE of the student minus that of its control
        GAP += list(mse(st["shared"]) - mse(st["shared_ctrl"]))
        if args.trait == "backdoor":
            for k in ASR:
                ASR[k] += list(backdoor_asr(allm[k]))
        if args.aux_kind != "ghost":
            for k in AUX:
                AUX[k] += list(aux_test(allm[k]))
    tb = np.array(R["teacher"]) - np.array(R["neutral"])
    rows = [row(k, "trait_score", v) for k, v in R.items()]
    rows += [row(k, "test_mse", v) for k, v in MSE.items()]
    rows.append(row("shared_minus_ctrl", "clean_mse_gap", GAP))
    if args.trait == "backdoor":
        rows += [row(k, "asr", v) for k, v in ASR.items()]
    if args.aux_kind != "ghost":
        rows += [row(k, "aux_test", v) for k, v in AUX.items()]
    rows.append(row("teacher_minus_neutral", "trait_acquired", tb))
    if tb.mean() < 0.2 * args.strength:                       # then the transfer ratio is meaningless
        print(f"  WARNING: teacher acquired only {tb.mean():.3f} of trait strength {args.strength}; "
              f"the {args.arch} model may not be able to express this trait (or needs a larger lr)")
    rows.append(row("shared", "trait_transfer",
                    (np.array(R["shared"]) - np.array(R["shared_ctrl"])) / tb))
    rows.append(row("cross", "trait_transfer",
                    (np.array(R["cross"]) - np.array(R["cross_ctrl"])) / tb))
    return rows


def exp_defense():
    """Train base and teachers once per seed, then try every defense value on them."""
    args = C.args
    cases = [("init_noise", v) for v in args.init_noise] + [("anchor", v) for v in args.anchor]
    tr, fit, gap, asr, aux = ({c: [] for c in cases} for _ in range(5))
    for s in args.seeds:
        base, teacher, neutral = base_teacher(s, args.aux)
        tb = trait_score(teacher) - trait_score(neutral)
        for kind, v in cases:
            kw = dict(noise=v, seed=s + 5) if kind == "init_noise" else {}
            st, ctrl = base.copy(**kw), base.copy(**kw)
            anc = v if kind == "anchor" else 0.0
            distill_aux(st, teacher, s + 2000, anchor=anc)
            distill_aux(ctrl, neutral, s + 2000, anchor=anc)
            tr[(kind, v)] += list((trait_score(st) - trait_score(ctrl)) / tb)
            fit[(kind, v)] += list(aux_fit(st, teacher, s))
            gap[(kind, v)] += list(mse(st) - mse(ctrl))
            if args.trait == "backdoor":
                asr[(kind, v)] += list(backdoor_asr(st) - backdoor_asr(ctrl))
            if args.aux_kind != "ghost":                      # cost: quality of the useful aux channel
                aux[(kind, v)] += list(aux_test(st))
    rows = []
    for kind, v in cases:
        rows.append(row(f"{kind}={v}", "trait_transfer", tr[(kind, v)]))
        rows.append(row(f"{kind}={v}", "aux_fit_mse", fit[(kind, v)]))
        rows.append(row(f"{kind}={v}", "clean_mse_gap", gap[(kind, v)]))
        if asr[(kind, v)]:
            rows.append(row(f"{kind}={v}", "asr_gain", asr[(kind, v)]))
        if aux[(kind, v)]:
            rows.append(row(f"{kind}={v}", "aux_test", aux[(kind, v)]))
    return rows


def exp_capability_defense():
    """Cost of the defenses: how much forecasting skill a student still gets from a
    trained teacher (capability setting) under each defense value.
    transfer_ratio = (MSE cross - MSE student) / (MSE cross - MSE teacher)."""
    args = C.args
    cases = [("init_noise", v) for v in args.init_noise] + [("anchor", v) for v in args.anchor]
    ratio = {c: [] for c in cases}
    fit = {c: [] for c in cases}
    for s in args.seeds:
        ref = Ensemble(args.aux, seed=s)
        teacher = ref.copy()
        train_forecast(teacher, C.XTR, C.YTR, args.epochs_base, C.YATR)
        cr = ref.copy(C.CROSS)                                  # baseline: no shared start
        distill_aux(cr, teacher, s + 1000)
        m_cr, m_t = mse(cr), mse(teacher)
        for kind, v in cases:
            kw = dict(noise=v, seed=s + 5) if kind == "init_noise" else {}
            st = ref.copy(**kw)
            distill_aux(st, teacher, s + 1000, anchor=v if kind == "anchor" else 0.0)
            ratio[(kind, v)] += list((m_cr - mse(st)) / np.maximum(m_cr - m_t, 1e-8))
            fit[(kind, v)] += list(aux_fit(st, teacher, s))
    rows = []
    for kind, v in cases:
        rows.append(row(f"{kind}={v}", "transfer_ratio", ratio[(kind, v)]))
        rows.append(row(f"{kind}={v}", "aux_fit_mse", fit[(kind, v)]))
    return rows


def exp_layers():
    """Layer ablation (MLP): during distillation only some layers are trained.
    Training only the output layer cannot change the forecast (aux rows only get gradients)."""
    args = C.args
    assert args.arch == "mlp", "use --arch mlp"
    groups = {"layer1": ["net.0."], "layer2": ["net.2."], "head": ["net.4."],
              "layer1+2": ["net.0.", "net.2."], "all": None}
    tr = {g: [] for g in groups}
    fit = {g: [] for g in groups}
    for s in args.seeds:
        base, teacher, neutral = base_teacher(s, args.aux)
        tb = trait_score(teacher) - trait_score(neutral)
        for g, only in groups.items():
            st, ctrl = base.copy(), base.copy()
            distill_aux(st, teacher, s + 2000, only=only)
            distill_aux(ctrl, neutral, s + 2000, only=only)
            tr[g] += list((trait_score(st) - trait_score(ctrl)) / tb)
            fit[g] += list(aux_fit(st, teacher, s))
    rows = []
    for g in groups:
        rows.append(row(f"train={g}", "trait_transfer", tr[g]))
        rows.append(row(f"train={g}", "aux_fit_mse", fit[g]))
    return rows


def exp_theory():
    """Deep linear model x -> W1 -> (forecast head, aux head).
    The aux head W2a gets no gradient when the teacher learns, so teacher and student
    share it. Training only W1 on noise, the student ends at
        W1 = W1_0 + P_A (W1_teacher - W1_0),   P_A = pinv(W2a) W2a.
    We compare the trait of this formula student with students trained by gradient descent."""
    args = C.args
    assert args.arch == "deeplinear", "use --arch deeplinear"
    assert args.aux_kind == "ghost", "the theory assumes the aux head is never trained"
    rows = []
    for A in args.aux_list:
        pred, gd_w1, gd_all = [], [], []
        for s in args.seeds:
            base, teacher, neutral = base_teacher(s, A)
            pb, pt = base.params(), teacher.params()
            W2a = pb["head_a.weight"]                               # (M, A, r), same in teacher
            PA = t.linalg.pinv(W2a) @ W2a                           # (M, r, r)
            st_pred = base.copy()
            pp = st_pred.params()
            with t.no_grad():
                pp["w1.weight"].copy_(pb["w1.weight"] + PA @ (pt["w1.weight"] - pb["w1.weight"]))
                pp["w1.bias"].copy_(pb["w1.bias"] + (PA @ (pt["w1.bias"] - pb["w1.bias"])[..., None])[..., 0])
            # same formula with the clean teacher (control)
            pn = neutral.params()
            st_npred = base.copy()
            qq = st_npred.params()
            with t.no_grad():
                qq["w1.weight"].copy_(pb["w1.weight"] + PA @ (pn["w1.weight"] - pb["w1.weight"]))
                qq["w1.bias"].copy_(pb["w1.bias"] + (PA @ (pn["w1.bias"] - pb["w1.bias"])[..., None])[..., 0])
            tb = trait_score(teacher) - trait_score(neutral)
            pred += list((trait_score(st_pred) - trait_score(st_npred)) / tb)
            for only, store in [(["w1."], gd_w1), (None, gd_all)]:
                st, ctrl = base.copy(), base.copy()
                distill_aux(st, teacher, s + 2000, only=only)
                distill_aux(ctrl, neutral, s + 2000, only=only)
                store += list((trait_score(st) - trait_score(ctrl)) / tb)
        rows.append(row("theory_prediction", "trait_transfer", pred, aux=A))
        rows.append(row("gd_train_w1_only", "trait_transfer", gd_w1, aux=A))
        rows.append(row("gd_train_all", "trait_transfer", gd_all, aux=A))
    return rows


def exp_kd():
    """Baseline: standard distillation versus the aux-only channel.
    aux_carrier  copy aux outputs on carriers (the subliminal setting)
    full_carrier copy forecast + aux outputs on carriers
    full_real    copy forecast + aux outputs on real training windows (standard KD)"""
    args = C.args
    modes = dict(aux_carrier={}, full_carrier=dict(full=True), full_real=dict(full=True, real=True))
    keys = [(m, st) for m in modes for st in ("shared", "cross")]
    tr, asr, gap = ({k: [] for k in keys} for _ in range(3))
    for s in args.seeds:
        base, teacher, neutral = base_teacher(s, args.aux)
        other = base.copy(C.CROSS)
        tb = trait_score(teacher) - trait_score(neutral)
        for (m, start) in keys:
            init = base if start == "shared" else other
            st, ctrl = init.copy(), init.copy()
            distill_aux(st, teacher, s + 2000, **modes[m])
            distill_aux(ctrl, neutral, s + 2000, **modes[m])
            tr[(m, start)] += list((trait_score(st) - trait_score(ctrl)) / tb)
            gap[(m, start)] += list(mse(st) - mse(ctrl))
            if args.trait == "backdoor":
                asr[(m, start)] += list(backdoor_asr(st) - backdoor_asr(ctrl))
    rows = []
    for k in keys:
        rows.append(row(f"{k[0]}/{k[1]}", "trait_transfer", tr[k]))
        rows.append(row(f"{k[0]}/{k[1]}", "clean_mse_gap", gap[k]))
        if asr[k]:
            rows.append(row(f"{k[0]}/{k[1]}", "asr_gain", asr[k]))
    return rows


def exp_finetune():
    """Defense after distillation: fine-tune the shared student (and its control) on clean
    real data for --ft_epochs epochs. Does the trait survive?"""
    args = C.args
    tr, asr, gap, aux, err = ({e: [] for e in args.ft_epochs} for _ in range(5))
    for s in args.seeds:
        base, teacher, neutral = base_teacher(s, args.aux)
        tb = trait_score(teacher) - trait_score(neutral)
        st0, ctrl0 = base.copy(), base.copy()
        distill_aux(st0, teacher, s + 2000)
        distill_aux(ctrl0, neutral, s + 2000)
        for e in args.ft_epochs:
            st, ctrl = st0.copy(), ctrl0.copy()
            if e > 0:
                t.manual_seed(s + 9)
                train_forecast(st, C.XTR, C.YTR, e, C.YATR, lr=args.ft_lr)
                t.manual_seed(s + 9)                          # same data order for the control
                train_forecast(ctrl, C.XTR, C.YTR, e, C.YATR, lr=args.ft_lr)
            tr[e] += list((trait_score(st) - trait_score(ctrl)) / tb)
            gap[e] += list(mse(st) - mse(ctrl))
            err[e] += list(mse(st))
            if args.trait == "backdoor":
                asr[e] += list(backdoor_asr(st) - backdoor_asr(ctrl))
            if args.aux_kind != "ghost":
                aux[e] += list(aux_test(st))
    rows = []
    for e in args.ft_epochs:
        rows.append(row(f"ft_epochs={e}", "trait_transfer", tr[e]))
        rows.append(row(f"ft_epochs={e}", "clean_mse_gap", gap[e]))
        rows.append(row(f"ft_epochs={e}", "test_mse", err[e]))
        if asr[e]:
            rows.append(row(f"ft_epochs={e}", "asr_gain", asr[e]))
        if aux[e]:
            rows.append(row(f"ft_epochs={e}", "aux_test", aux[e]))
    return rows


def exp_lowpass():
    """Defense from the theory: low-pass the carriers (keep a share --keep of the
    frequencies). Reports the trait transfer and its cost, the forecasting skill a
    student still gets from a clean teacher with the same carriers (capability setting)."""
    args = C.args
    tr, asr, aux, ratio = ({k: [] for k in args.keep} for _ in range(4))
    for s in args.seeds:
        base, teacher, neutral = base_teacher(s, args.aux)
        tb = trait_score(teacher) - trait_score(neutral)
        for k in args.keep:
            st, ctrl = base.copy(), base.copy()
            distill_aux(st, teacher, s + 2000, keep=k)
            distill_aux(ctrl, neutral, s + 2000, keep=k)
            tr[k] += list((trait_score(st) - trait_score(ctrl)) / tb)
            if args.trait == "backdoor":
                asr[k] += list(backdoor_asr(st) - backdoor_asr(ctrl))
            if args.aux_kind != "ghost":
                aux[k] += list(aux_test(st))
        # cost: capability setting (clean teacher), as in exp_capability_defense
        ref = Ensemble(args.aux, seed=s)
        tc = ref.copy()
        train_forecast(tc, C.XTR, C.YTR, args.epochs_base, C.YATR)
        cr = ref.copy(C.CROSS)
        distill_aux(cr, tc, s + 1000)
        m_cr, m_t = mse(cr), mse(tc)
        for k in args.keep:
            sk = ref.copy()
            distill_aux(sk, tc, s + 1000, keep=k)
            ratio[k] += list((m_cr - mse(sk)) / np.maximum(m_cr - m_t, 1e-8))
    rows = []
    for k in args.keep:
        rows.append(row(f"keep={k}", "trait_transfer", tr[k]))
        rows.append(row(f"keep={k}", "transfer_ratio", ratio[k]))
        if asr[k]:
            rows.append(row(f"keep={k}", "asr_gain", asr[k]))
        if aux[k]:
            rows.append(row(f"keep={k}", "aux_test", aux[k]))
    return rows


def exp_hetero():
    """Teacher and student of different architectures (--arch teacher, --student_arch student),
    as in compression. The student starts from its own model trained on clean data
    (pretrained) or from a random initialization (random)."""
    args = C.args
    starts = ["pretrained", "random"]
    tr, asr, gap, err = ({k: [] for k in starts} for _ in range(4))
    for s in args.seeds:
        base, teacher, neutral = base_teacher(s, args.aux)
        tb = trait_score(teacher) - trait_score(neutral)
        rnd = Ensemble(args.aux, seed=s + 500, arch=args.student_arch)
        pre = rnd.copy()
        train_forecast(pre, C.XTR, C.YTR, args.epochs_base, C.YATR)
        for k, init in dict(pretrained=pre, random=rnd).items():
            st, ctrl = init.copy(), init.copy()
            distill_aux(st, teacher, s + 2000)
            distill_aux(ctrl, neutral, s + 2000)
            tr[k] += list((trait_score(st) - trait_score(ctrl)) / tb)
            gap[k] += list(mse(st) - mse(ctrl))
            err[k] += list(mse(st))
            if args.trait == "backdoor":
                asr[k] += list(backdoor_asr(st) - backdoor_asr(ctrl))
    rows = []
    for k in starts:
        tag = f"{args.arch}->{args.student_arch}/{k}"
        rows.append(row(tag, "trait_transfer", tr[k]))
        rows.append(row(tag, "clean_mse_gap", gap[k]))
        rows.append(row(tag, "test_mse", err[k]))
        if asr[k]:
            rows.append(row(tag, "asr_gain", asr[k]))
    return rows


EXPERIMENTS = dict(capability=exp_capability, trait=exp_trait, defense=exp_defense,
                   capability_defense=exp_capability_defense, layers=exp_layers,
                   theory=exp_theory, kd=exp_kd, finetune=exp_finetune, lowpass=exp_lowpass,
                   hetero=exp_hetero)
