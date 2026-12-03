"""
IJIST extra analyses -- ranking, per-class and confidence figures on the CLEAN
565-image test set, all computed from the cached per-backbone softmax
probabilities written by paper/experiments/01_eval_and_ablation.ipynb
(.nb1out/cache_{efficientnet_b1,convnext_tiny,swin_tiny}_test.npz).

Conventions are copied from scripts/ijist_cheap_reruns.py so the numbers sit
beside those: rows aligned by path across backbones, restriction to the clean set
via val_dedup_results/test_clean_manifest.csv (matched on class folder +
filename), equal-weight probability averaging for E, C, S, EC, ES, CS, ECS, and
an UNSTRATIFIED paired bootstrap (rng = default_rng(42); idx = rng.integers(0, n,
(2000, n))) shared by all configurations, with percentile 95% CIs.

Step 0 checks n == 565, ECS accuracy == 0.87787610 and ECS macro OvR AUC rounds
to 0.9813, and aborts otherwise.

  A  per config: top-1 / top-2 accuracy, MRR, mean NLL
  B  paired bootstrap ECS minus X for top-2, MRR, NLL (CI + two-sided boot p)
  C  Holm-Bonferroni over the 6 macro-AUC comparisons, and separately over the
     6 accuracy comparisons (ECS minus E, C, S, EC, ES, CS)
  D  ECS per class: recall / precision with counts, Clopper-Pearson 95% CI on
     each class's sensitivity
  E  per config: # predictions with max prob < 0.4 and < 0.5, mean max prob
  F  ECS confusion matrix (rows true, cols predicted), checked against
     .nb1out/confusion_ECS_counts.csv

Bootstrap p-value: min(1, 2 * min(mean(boot <= 0), mean(boot >= 0))).

Run locally: ./venv/Scripts/python.exe scripts/ijist_extra_analyses.py
Needs numpy, scipy and scikit-learn.
Writes .nb1out/ijist_extra_analyses.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / ".nb1out"
SEED, N_BOOT = 42, 2000
BACKBONES = {"E": "efficientnet_b1", "C": "convnext_tiny", "S": "swin_tiny"}
CONFIGS = ["E", "C", "S", "EC", "ES", "CS", "ECS"]
OTHERS = CONFIGS[:-1]


# ---------------------------------------------------------------- loading
def key(path: str) -> str:
    """Class folder + filename: the last two path components."""
    parts = str(path).replace("\\", "/").rstrip("/").split("/")
    return "/".join(parts[-2:])


def manifest() -> set[str]:
    with open(NB / "val_dedup_results" / "test_clean_manifest.csv", encoding="utf-8") as f:
        next(f)
        return {key(line.rsplit(",", 1)[0].strip()) for line in f if line.strip()}


def load():
    probs, labels, paths, classes = {}, None, None, None
    for k, name in BACKBONES.items():
        d = np.load(NB / f"cache_{name}_test.npz", allow_pickle=True)
        order = np.argsort(d["paths"])  # align by path, not by file order
        probs[k] = d["probs"][order].astype(np.float64)
        p, y, c = d["paths"][order], d["labels"][order], [str(x) for x in d["classes"]]
        if paths is None:
            paths, labels, classes = p, y, c
        assert np.array_equal(p, paths) and np.array_equal(y, labels) and c == classes
    keep = manifest()
    m = np.array([key(p) in keep for p in paths])
    return {k: v[m] for k, v in probs.items()}, labels[m].astype(int), classes


def cfg_probs(probs, cfg):
    return sum(probs[k] for k in cfg) / len(cfg)


# ---------------------------------------------------------------- metrics
def true_rank(p, y):
    """1-based rank of the true class (1 = highest probability)."""
    pt = p[np.arange(len(y)), y]
    return 1 + (p > pt[:, None]).sum(1)


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def top2(p, y):
    return float((true_rank(p, y) <= 2).mean())


def mrr(p, y):
    return float((1.0 / true_rank(p, y)).mean())


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def auc(p, y):
    return float(roc_auc_score(y, p, multi_class="ovr", average="macro"))


FNS = {"accuracy": acc, "top2": top2, "mrr": mrr, "nll": nll, "macro_auc": auc}


# ---------------------------------------------------------------- bootstrap
def boot_idx(n):
    return np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))


def boot_p(d):
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def paired(pa, pb, y, idx, metric):
    f = FNS[metric]
    d = np.array([f(pa[i], y[i]) - f(pb[i], y[i]) for i in idx])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return dict(observed=f(pa, y) - f(pb, y), ci_lo=float(lo), ci_hi=float(hi), p_boot=boot_p(d))


def holm(pvals: dict[str, float], alpha=0.05):
    names = sorted(pvals, key=lambda k: pvals[k])
    m, running, out, stop = len(names), 0.0, {}, False
    for i, k in enumerate(names):
        adj = min(1.0, (m - i) * pvals[k])
        running = max(running, adj)  # enforce monotonicity
        stop = stop or pvals[k] > alpha / (m - i)
        out[k] = dict(p_raw=pvals[k], p_holm=running, rank=i + 1, survives=bool(not stop and running <= alpha))
    return out


def clopper_pearson(k, n, a=0.05):
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


# ---------------------------------------------------------------- main
def main():
    pr, y, classes = load()
    n = len(y)
    P = {c: cfg_probs(pr, c) for c in CONFIGS}
    ecs = P["ECS"]

    # ---- step 0
    a0, u0 = acc(ecs, y), auc(ecs, y)
    print(f"step 0: n={n} (565)  ECS acc={a0:.8f} (0.87787610)  ECS macro AUC={u0:.6f} (0.9813)")
    assert n == 565, n
    assert abs(a0 - 0.87787610) < 1e-6, a0
    assert round(u0, 4) == 0.9813, u0
    print("step 0: OK")

    idx = boot_idx(n)
    out = dict(n_test=n, test_set="clean 565 (pHash-deduplicated)", seed=SEED, n_boot=N_BOOT,
               bootstrap="unstratified paired percentile, shared indices",
               p_value_rule="min(1, 2*min(mean(boot<=0), mean(boot>=0)))",
               classes=classes, step0=dict(accuracy=a0, macro_auc=u0, passed=True))

    # ---- A
    print("\nA per config: top1  top2  MRR  NLL")
    out["A_per_config"] = {}
    for c in CONFIGS:
        r = {k: FNS[k](P[c], y) for k in ("accuracy", "top2", "mrr", "nll", "macro_auc")}
        out["A_per_config"][c] = r
        print(f"  {c:3s} {r['accuracy']:.4f} {r['top2']:.4f} {r['mrr']:.4f} {r['nll']:.4f}")

    # ---- B
    print("\nB paired bootstrap ECS minus X: diff [95% CI] p")
    out["B_ecs_minus"] = {}
    for c in OTHERS:
        out["B_ecs_minus"][c] = {m: paired(ecs, P[c], y, idx, m) for m in ("top2", "mrr", "nll")}
        print(f"  vs {c:3s} " + "  ".join(
            f"{m}={v['observed']:+.4f}[{v['ci_lo']:+.4f},{v['ci_hi']:+.4f}] p={v['p_boot']:.4f}"
            for m, v in out["B_ecs_minus"][c].items()))

    # ---- C
    out["C_holm"] = {}
    for m in ("macro_auc", "accuracy"):
        raw = {c: paired(ecs, P[c], y, idx, m) for c in OTHERS}
        h = holm({c: r["p_boot"] for c, r in raw.items()})
        out["C_holm"][m] = {c: {**raw[c], **h[c]} for c in OTHERS}
        print(f"\nC Holm family: {m} (ECS minus X)")
        for c in OTHERS:
            r = out["C_holm"][m][c]
            print(f"  vs {c:3s} {r['observed']:+.4f}[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] "
                  f"p_raw={r['p_raw']:.4f} p_holm={r['p_holm']:.4f} {'SURVIVES' if r['survives'] else 'ns'}")

    # ---- F (computed before D, which reads it)
    pred = ecs.argmax(1)
    K = len(classes)
    cm = np.zeros((K, K), dtype=int)
    np.add.at(cm, (y, pred), 1)
    with open(NB / "confusion_ECS_counts.csv", encoding="utf-8") as f:
        rows = [line.strip().split(",") for line in f if line.strip()]
    assert rows[0][1:] == classes, rows[0]
    ref = np.array([[int(v) for v in r[1:]] for r in rows[1:]])
    assert [r[0] for r in rows[1:]] == classes
    cm_match = bool(np.array_equal(cm, ref))
    out["F_confusion_ECS"] = dict(rows_true_cols_pred=cm.tolist(), matches_csv=cm_match)

    # ---- D
    print("\nD ECS per class: recall (k/n) [CP 95%]  precision (k/n)")
    out["D_ecs_per_class"] = {}
    for i, c in enumerate(classes):
        tp, nt, npred = int(cm[i, i]), int(cm[i].sum()), int(cm[:, i].sum())
        lo, hi = clopper_pearson(tp, nt)
        out["D_ecs_per_class"][c] = dict(tp=tp, n_true=nt, n_pred=npred, recall=tp / nt,
                                         precision=tp / npred if npred else None,
                                         recall_cp95=[lo, hi])
        print(f"  {c:22s} {tp/nt:.4f} ({tp}/{nt}) [{lo:.4f},{hi:.4f}]  {tp/npred:.4f} ({tp}/{npred})")

    # ---- E
    print("\nE confidence: #max<0.4  #max<0.5  mean max prob")
    out["E_confidence"] = {}
    for c in CONFIGS:
        mx = P[c].max(1)
        r = dict(n_below_0_4=int((mx < 0.4).sum()), n_below_0_5=int((mx < 0.5).sum()), mean_max_prob=float(mx.mean()))
        out["E_confidence"][c] = r
        print(f"  {c:3s} {r['n_below_0_4']:3d} {r['n_below_0_5']:3d} {r['mean_max_prob']:.4f}")

    print("\nF ECS confusion (rows true, cols predicted)", classes)
    for c, row in zip(classes, cm):
        print(f"  {c:22s} {row.tolist()}")
    print(f"  matches confusion_ECS_counts.csv: {cm_match}")
    assert cm_match, "ECS confusion matrix differs from .nb1out/confusion_ECS_counts.csv"

    out_path = NB / "ijist_extra_analyses.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
