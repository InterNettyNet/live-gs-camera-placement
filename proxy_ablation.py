# Does the proxy beat simpler indicators? Recompute several training-free indicators for every trained run
# (experiments 1-3) and measure how well each predicts the measured PSNR_fg.
import json, itertools, os
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
import proxy

EXPS = {  # results file -> evaluation views used for that experiment
    "results.jsonl": slice(0, 30), "results_heldout.jsonl": slice(15, 30),
    "results_exp2.jsonl": slice(15, 30), "results_exp3.jsonl": slice(0, 30),
}
_meta = {}
meta = lambda f: _meta.setdefault(f, dict(np.load(f"{f}/meta.npz")))


def per_view(m, S, kind, sigma=20.0):
    th = proxy.angle_gap(m, S)  # [P,J] deg, inf if no selected camera sees p
    k = m["vis_cand"][:, S].sum(1)
    vt = m["vis_test"]
    if kind == "proxy":
        g = np.exp(-th**2 / (2 * sigma**2)) * (k >= 2)[:, None]
    elif kind == "proxy_no_multi":
        g = np.exp(-th**2 / (2 * sigma**2))
    elif kind == "coverage1":
        g = np.broadcast_to((k >= 1)[:, None], th.shape).astype(float)
    elif kind == "coverage2":
        g = np.broadcast_to((k >= 2)[:, None], th.shape).astype(float)
    elif kind == "neg_angle":
        g = -np.minimum(th, 180.0)
    else:
        raise ValueError(kind)
    return (g * vt).sum(0) / np.maximum(vt.sum(0), 1)


def load_runs():
    runs = []
    for fn, E in EXPS.items():
        if not os.path.exists(fn):
            continue
        for l in open(fn):
            r = json.loads(l)
            r["exp"], r["E"], r["y"] = fn, E, float(np.mean(r["psnr_fg"][E]))
            runs.append(r)
    return runs


def pair_acc(groups):
    """Fraction of layout pairs (same N, same state) whose order the indicator gets right (ties in y skipped)."""
    ok = tot = 0
    for g in groups.values():
        for a, b in itertools.combinations(g, 2):
            if abs(a[1] - b[1]) < 0.2:  # within ~2 seed-std: not a real difference
                continue
            tot += 1
            s = (a[0] - b[0]) * (a[1] - b[1])
            ok += 1.0 if s > 0 else 0.5 if a[0] == b[0] else 0.0  # indicator tie = coin flip
    return ok / max(tot, 1), tot


if __name__ == "__main__":
    runs = load_runs()
    kinds = [("n", None), ("coverage1", None), ("coverage2", None), ("neg_angle", None), ("proxy_no_multi", 20.0)] + \
            [("proxy", s) for s in (10.0, 15.0, 20.0, 30.0, 45.0)]
    rows = []
    for kind, sig in kinds:
        xs, ys, groups = [], [], defaultdict(list)
        for r in runs:
            x = r["n"] if kind == "n" else float(np.mean(per_view(meta(r["frame"]), r["cams"], kind, sig or 20.0)[r["E"]]))
            xs.append(x); ys.append(r["y"])
            groups[(r["exp"], r["frame"], r["n"])].append((x, r["y"]))
        acc, tot = pair_acc(groups)
        rows.append(dict(indicator=kind if sig is None else f"{kind}(sigma={sig:g})",
                         spearman_all=float(spearmanr(xs, ys)[0]), pair_acc_same_n=acc, pairs=tot))
        print(f"{rows[-1]['indicator']:24s} spearman={rows[-1]['spearman_all']:.3f}  same-N pair acc={acc:.3f} ({tot} pairs)", flush=True)
    json.dump(rows, open("proxy_ablation.json", "w"), indent=1)
