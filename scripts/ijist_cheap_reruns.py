"""
IJIST pre-submission reruns -- every analysis the review asked for that needs no
GPU. Runs on the cached per-backbone softmax probabilities written by
paper/experiments/01_eval_and_ablation.ipynb (.nb1out/cache_*_{val,test}.npz).

Method is copied from that notebook so new numbers sit beside the old ones:
equal-weight probability averaging, 10 equal-width ECE bins, temperature fitted
by golden-section search on log(p) NLL, and an UNSTRATIFIED paired bootstrap
(rng = default_rng(42); idx = rng.integers(0, n, (2000, n))) shared by all
configurations.

Step 0 reproduces the published numbers and aborts if any differ, so nothing
below it can silently rest on a different data basis.

  R1  paired bootstrap: ECS minus each of E, C, S, EC, ES, CS
  R2  temperature refit on the CLEAN 548-image val set, for every config
  R3  95% CIs for ECE and Brier, per config, before and after scaling
  R4  paired bootstrap on ECE / Brier after scaling: ECS minus each config
  R5  validation weight search redone on clean val; tuned vs equal on test
  R6  paired bootstrap of the reduction itself: raw minus scaled ECE / Brier

Run locally: ./venv/Scripts/python.exe scripts/ijist_cheap_reruns.py [--only-r6]
Run on Kaggle (CPU is enough): attach a dataset holding the 9 input files (any
folder layout), paste this file into a cell or upload it, then run it. Inputs are
found by filename under /kaggle/input; output goes to /kaggle/working.
Needs only numpy and scikit-learn, both preinstalled on Kaggle.
Writes .nb1out/ijist_cheap_reruns.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import matthews_corrcoef, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
SEED, N_BOOT, N_BINS = 42, 2000, 10
BACKBONES = {"E": "efficientnet_b1", "C": "convnext_tiny", "S": "swin_tiny"}
CONFIGS = ["E", "C", "S", "EC", "ES", "CS", "ECS"]
INPUTS = [f"cache_{b}_{s}.npz" for b in BACKBONES.values() for s in ("test", "val")] + [
    "results.json", "test_clean_manifest.csv", "val_clean_manifest.csv"]

# Resolved in main(): each input is found by filename anywhere under --data-dir,
# so the files can sit flat in a Kaggle dataset or in the repo's .nb1out tree.
FILES: dict[str, Path] = {}


def resolve_inputs(data_dir: Path) -> None:
    for name in INPUTS:
        hits = sorted(data_dir.rglob(name))
        if not hits:
            raise SystemExit(f"missing input {name} under {data_dir}")
        if len(hits) > 1:
            raise SystemExit(f"ambiguous input {name}: {[str(h) for h in hits]}")
        FILES[name] = hits[0]


# ---------------------------------------------------------------- loading
def manifest(name: str) -> set[str]:
    with open(FILES[name], encoding="utf-8") as f:
        next(f)
        return {line.rsplit(",", 1)[0].strip() for line in f if line.strip()}


def load(split: str):
    probs, labels, paths, classes = {}, None, None, None
    for k, name in BACKBONES.items():
        d = np.load(FILES[f"cache_{name}_{split}.npz"], allow_pickle=True)
        order = np.argsort(d["paths"])  # align by path, not by file order
        probs[k] = d["probs"][order].astype(np.float64)
        p, y, c = d["paths"][order], d["labels"][order], list(d["classes"])
        if paths is None:
            paths, labels, classes = p, y, c
        assert np.array_equal(p, paths) and np.array_equal(y, labels) and c == classes
    return probs, labels, paths, classes


def subset(probs, labels, paths, keep: set[str]):
    m = np.array([p in keep for p in paths])
    return {k: v[m] for k, v in probs.items()}, labels[m]


def cfg_probs(probs, cfg, w=None):
    if w is None:
        return sum(probs[k] for k in cfg) / len(cfg)
    return sum(w[k] * probs[k] for k in "ECS")


# ---------------------------------------------------------------- metrics
def ece_mce(p, y):
    conf, correct = p.max(1), (p.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, N_BINS + 1)
    ece = mce = 0.0
    for i in range(N_BINS):
        lo, hi = edges[i], edges[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        gap = abs(correct[m].mean() - conf[m].mean())
        ece += m.sum() / len(y) * gap
        mce = max(mce, gap)
    return float(ece), float(mce)


def brier(p, y):
    onehot = np.eye(p.shape[1])[y]
    return float(((p - onehot) ** 2).sum(1).mean())


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def macro_auc(p, y):
    return float(np.mean([roc_auc_score((y == c).astype(int), p[:, c]) for c in range(p.shape[1])]))


def metrics(p, y):
    e, m = ece_mce(p, y)
    pred = p.argmax(1)
    return dict(accuracy=float((pred == y).mean()), macro_auc=macro_auc(p, y),
                mcc=float(matthews_corrcoef(y, pred)), ece=e, mce=m,
                brier=brier(p, y), nll=nll(p, y),
                mean_conf=float(p.max(1).mean()))


# ---------------------------------------------------------------- temperature
def apply_T(p, T):
    z = np.log(np.clip(p, 1e-12, 1)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_T(p, y, lo=0.25, hi=10.0, iters=60):
    f = lambda T: nll(apply_T(p, T), y)
    gr = (np.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - gr * (b - a), a + gr * (b - a)
    for _ in range(iters):
        if f(c) < f(d):
            b, d = d, c
            c = b - gr * (b - a)
        else:
            a, c = c, d
            d = a + gr * (b - a)
    return float((a + b) / 2)


# ---------------------------------------------------------------- bootstrap
def boot_idx(n):
    return np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))


def summarise(arr, obs, lower_is_better=False):
    lo, hi = np.percentile(arr, [2.5, 97.5])
    fav = float((arr < 0).mean()) if lower_is_better else float((arr > 0).mean())
    return dict(observed=float(obs), ci_lo=float(lo), ci_hi=float(hi),
                frac_favouring_first=fav, ci_excludes_zero=bool(not (lo <= 0 <= hi)))


def paired(pa, pb, y, idx, which=("accuracy", "macro_auc", "mcc", "ece", "brier")):
    fns = {"accuracy": lambda p, yy: float((p.argmax(1) == yy).mean()),
           "macro_auc": macro_auc,
           "mcc": lambda p, yy: float(matthews_corrcoef(yy, p.argmax(1))),
           "ece": lambda p, yy: ece_mce(p, yy)[0],
           "brier": brier}
    out = {}
    for m in which:
        f = fns[m]
        d = np.array([f(pa[i], y[i]) - f(pb[i], y[i]) for i in idx])
        out[m] = summarise(d, f(pa, y) - f(pb, y), lower_is_better=m in ("ece", "brier"))
    return out


def single_ci(p, y, idx):
    e = np.array([ece_mce(p[i], y[i])[0] for i in idx])
    b = np.array([brier(p[i], y[i]) for i in idx])
    return dict(ece=[float(x) for x in np.percentile(e, [2.5, 97.5])],
                brier=[float(x) for x in np.percentile(b, [2.5, 97.5])])


def weight_search(pv, yv):
    grid = [i / 10 for i in range(11)]
    best = None
    for a in grid:
        for b in grid:
            c = round(1 - a - b, 10)
            if c < -1e-9:
                continue
            w = {"E": a, "C": b, "S": max(c, 0.0)}
            acc = float((cfg_probs(pv, "ECS", w).argmax(1) == yv).mean())
            if best is None or acc > best[1]:
                best = (w, acc)
    return best


# ---------------------------------------------------------------- main
def main():
    on_kaggle = Path("/kaggle/input").exists()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path,
                    default=Path("/kaggle/input") if on_kaggle else ROOT / ".nb1out")
    ap.add_argument("--out-dir", type=Path,
                    default=Path("/kaggle/working") if on_kaggle else ROOT / ".nb1out")
    ap.add_argument("--only-r6", action="store_true",
                    help="skip the slow R1/R4/R5 bootstraps; still runs the reproduction gate")
    # parse_known_args: a Jupyter/Kaggle kernel passes its own -f argument
    args, _ = ap.parse_known_args()
    resolve_inputs(args.data_dir)
    for name, p in FILES.items():
        print(f"  input {name:32s} {p}")

    pt_all, yt_all, paths_t, _ = load("test")
    pv_all, yv_all, paths_v, _ = load("val")
    pt, yt = subset(pt_all, yt_all, paths_t, manifest("test_clean_manifest.csv"))
    pv, yv = subset(pv_all, yv_all, paths_v, manifest("val_clean_manifest.csv"))
    print(f"test clean n={len(yt)} (expect 565)  val full n={len(yv_all)}  val clean n={len(yv)} (expect 548)")
    assert len(yt) == 565 and len(yv) == 548 and len(yv_all) == 748

    # ---- step 0: reproduce what the paper reports
    pub = json.loads(FILES["results.json"].read_text(encoding="utf-8"))
    ecs_t = cfg_probs(pt, "ECS")
    m = metrics(ecs_t, yt)
    T_full = fit_T(cfg_probs(pv_all, "ECS"), yv_all)
    w_full, _ = weight_search(pv_all, yv_all)
    tuned_acc = float((cfg_probs(pt, "ECS", w_full).argmax(1) == yt).mean())
    repro = dict(ecs_acc=(m["accuracy"], 0.8778761061946903),
                 ecs_ece=(m["ece"], pub["temperature_scaling"]["test_ece_before"]),
                 T_full_val=(T_full, pub["temperature_scaling"]["T"]),
                 ece_after_T_full=(ece_mce(apply_T(ecs_t, T_full), yt)[0],
                                   pub["temperature_scaling"]["test_ece_after"]),
                 tuned_test_acc=(tuned_acc, pub["weight_search_secondary"]["test_accuracy_tuned"]))
    for k, (got, want) in repro.items():
        ok = abs(got - want) < 1e-4
        print(f"  repro {k:18s} got {got:.5f} published {want:.5f}  {'OK' if ok else 'MISMATCH'}")
        assert ok, f"reproduction failed for {k}; stop -- data basis differs from the paper"
    assert w_full == pub["weight_search_secondary"]["best_weights"], (w_full, pub["weight_search_secondary"])
    idx = boot_idx(len(yt))
    old = pub["paired_bootstrap_ensemble_minus_swin"]["macro-AUC"]
    new = paired(ecs_t, cfg_probs(pt, "S"), yt, idx, which=("macro_auc",))["macro_auc"]
    print(f"  repro ECS-S AUC CI got [{new['ci_lo']:.4f},{new['ci_hi']:.4f}] "
          f"published [{old['ci_lo']:.4f},{old['ci_hi']:.4f}]")

    out = dict(n_test=565, n_val_clean=548, n_val_full=748, seed=SEED, n_boot=N_BOOT,
               bootstrap="unstratified paired percentile, shared indices (as notebook 01)",
               reproduction={k: dict(got=g, published=w) for k, (g, w) in repro.items()})

    # ---- R1: ECS minus every other config, raw probabilities
    print("\nR1 paired bootstrap, ECS minus X (raw)" + ("  [skipped: --only-r6]" if args.only_r6 else ""))
    out["R1_ecs_minus"] = {}
    for c in ([] if args.only_r6 else CONFIGS[:-1]):
        r = paired(ecs_t, cfg_probs(pt, c), yt, idx)
        out["R1_ecs_minus"][c] = r
        print(f"  vs {c:3s} " + "  ".join(
            f"{k}={v['observed']:+.4f}[{v['ci_lo']:+.4f},{v['ci_hi']:+.4f}]{'*' if v['ci_excludes_zero'] else ''}"
            for k, v in r.items()))

    # ---- R2/R3: temperature per config, fitted on clean val
    print("\nR2/R3 temperature on clean val -> test")
    out["R2_temperature"] = {}
    scaled = {}
    for c in CONFIGS:
        T_clean = fit_T(cfg_probs(pv, c), yv)
        T_contam = fit_T(cfg_probs(pv_all, c), yv_all)
        raw = cfg_probs(pt, c)
        ts = apply_T(raw, T_clean)
        scaled[c] = ts
        before, after = metrics(raw, yt), metrics(ts, yt)
        assert before["accuracy"] == after["accuracy"]
        out["R2_temperature"][c] = dict(T_clean_val=T_clean, T_full_val=T_contam,
                                        raw=before, scaled=after,
                                        raw_ci=single_ci(raw, yt, idx), scaled_ci=single_ci(ts, yt, idx))
        print(f"  {c:3s} T_clean={T_clean:.4f} (full {T_contam:.4f})  "
              f"ECE {before['ece']:.4f}->{after['ece']:.4f}  Brier {before['brier']:.4f}->{after['brier']:.4f}  "
              f"NLL {before['nll']:.4f}->{after['nll']:.4f}")

    # ---- R4: after scaling, is the ensemble better calibrated than each config?
    print("\nR4 paired bootstrap after scaling, ECS minus X (negative = ensemble better)"
          + ("  [skipped: --only-r6]" if args.only_r6 else ""))
    out["R4_scaled_ecs_minus"] = {}
    for c in ([] if args.only_r6 else CONFIGS[:-1]):
        r = paired(scaled["ECS"], scaled[c], yt, idx, which=("ece", "brier"))
        out["R4_scaled_ecs_minus"][c] = r
        print(f"  vs {c:3s} " + "  ".join(
            f"{k}={v['observed']:+.4f}[{v['ci_lo']:+.4f},{v['ci_hi']:+.4f}]{'*' if v['ci_excludes_zero'] else ''}"
            for k, v in r.items()))

    # ---- R6: is the reduction from temperature scaling itself significant?
    # Paired over the same test resamples: raw minus scaled (positive = scaling helped).
    # T is held fixed at its clean-val fit, so this CI covers test-sampling noise only,
    # not uncertainty in T itself.
    print("\nR6 paired bootstrap, raw minus scaled (positive = scaling reduced it)")
    out["R6_scaling_reduction"] = {}
    for c in CONFIGS:
        raw = cfg_probs(pt, c)
        r = paired(raw, scaled[c], yt, idx, which=("ece", "brier"))
        # paired() scores 'favouring first' as lower-is-better; flip so it reads as
        # 'fraction of resamples where scaling reduced the metric'
        for v in r.values():
            v["frac_scaling_helped"] = 1.0 - v.pop("frac_favouring_first")
        out["R6_scaling_reduction"][c] = r
        print(f"  {c:3s} " + "  ".join(
            f"{k}={v['observed']:+.4f}[{v['ci_lo']:+.4f},{v['ci_hi']:+.4f}]{'*' if v['ci_excludes_zero'] else ''}"
            f" helped {v['frac_scaling_helped']:.3f}"
            for k, v in r.items()))

    out_name = "ijist_reruns_r6_only.json" if args.only_r6 else "ijist_cheap_reruns.json"
    out_path = args.out_dir / out_name
    if args.only_r6:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nwrote {out_path}")
        return

    # ---- R5: weight search on clean val
    w_clean, acc_clean = weight_search(pv, yv)
    p_tuned = cfg_probs(pt, "ECS", w_clean)
    p_tuned_full = cfg_probs(pt, "ECS", w_full)
    out["R5_weight_search"] = dict(
        best_weights_full_val=w_full, best_weights_clean_val=w_clean,
        clean_val_acc_tuned=acc_clean,
        clean_val_acc_equal=float((cfg_probs(pv, "ECS").argmax(1) == yv).mean()),
        test_tuned_clean=metrics(p_tuned, yt),
        tuned_clean_minus_equal=paired(p_tuned, ecs_t, yt, idx),
        tuned_full_minus_equal=paired(p_tuned_full, ecs_t, yt, idx))
    print(f"\nR5 best weights full val {w_full}  clean val {w_clean}")
    for k in ("tuned_full_minus_equal", "tuned_clean_minus_equal"):
        r = out["R5_weight_search"][k]
        print(f"  {k}: " + "  ".join(
            f"{m}={v['observed']:+.4f}[{v['ci_lo']:+.4f},{v['ci_hi']:+.4f}]{'*' if v['ci_excludes_zero'] else ''}"
            for m, v in r.items()))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
