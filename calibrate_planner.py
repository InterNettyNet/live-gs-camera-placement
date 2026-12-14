# Fit the planner's Q -> PSNR calibration on the trained synthetic runs (experiments 1-3).
#   mean PSNR ~ quadratic(mean q) + d * (1 - arc/360)      p10 PSNR ~ quadratic(CVaR0.2 q) + d' * (1 - arc/360)
# The arc term absorbs the stage/all-around offset seen in the runs (only two arcs are observed, so it is an
# interpolation for other arcs). Also reports leave-one-setting-out checks of the quadratic part.
import json
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
import planner
from proxy_ablation import load_runs

ARC = {"full": 360.0, "stage": 180.0}
fasts = {k: planner.ViewerFast(planner.Venue(arc=a).metas(seed=1)) for k, a in ARC.items()}  # seed differs from plan()

G = defaultdict(list)
for r in load_runs():
    cfg = "stage" if r["exp"] == "results_exp3.jsonl" else "full"
    G[(cfg, r["exp"].split(".")[0], r["layout"].split("_")[0].rstrip("123"), r["n"], tuple(r["cams"]))] += list(np.array(r["psnr_fg"])[r["E"]])
rows = []
for (cfg, ex, fam, n, S), ys in G.items():
    qv = np.sort(fasts[cfg].views(list(S)))
    rows.append(dict(cfg=cfg, exp=ex, fam=fam, n=n, cams=list(S), q=float(qv.mean()), cvar=float(qv[: max(1, len(qv) // 5)].mean()),
                     y=float(np.mean(ys)), y10=float(np.quantile(ys, 0.1))))


def design(q, arc):
    q, s = np.asarray(q, float), 1 - np.asarray(arc, float) / 360
    return np.c_[q**2, q, np.ones_like(q), s]


def fit(rs, x, y, arc_term=True):
    X = design([r[x] for r in rs], [ARC[r["cfg"]] for r in rs])
    if not arc_term:
        X = X[:, :3]
    c = np.linalg.lstsq(X, [r[y] for r in rs], rcond=None)[0]
    return np.r_[c, 0.0] if not arc_term else c


res = {"spearman_q_mean": round(float(spearmanr([r["q"] for r in rows], [r["y"] for r in rows])[0]), 3),
       "spearman_cvar_p10": round(float(spearmanr([r["cvar"] for r in rows], [r["y10"] for r in rows])[0]), 3)}
for name, x, y in (("mean", "q", "y"), ("p10", "cvar", "y10")):
    for at in (False, True):
        c = fit(rows, x, y, at)
        mae = np.mean([abs(design([r[x]], [ARC[r["cfg"]]])[0] @ c - r[y]) for r in rows])
        res[f"in_sample_mae_{name}_{'arc' if at else 'noarc'}"] = round(float(mae), 2)
    for tr, te in (("full", "stage"), ("stage", "full")):  # quadratic only: the arc term cannot be fitted on one setting
        c = fit([r for r in rows if r["cfg"] == tr], x, y, False)
        res[f"loso_mae_{name}_{tr}->{te}"] = round(float(np.mean([abs(design([r[x]], [360])[0] @ c - r[y]) for r in rows if r["cfg"] == te])), 2)
print(json.dumps(res, indent=1))
json.dump({"mean": fit(rows, "q", "y").tolist(), "p10": fit(rows, "cvar", "y10").tolist(), "n_layouts": len(rows), "checks": res,
           "note": "per-state 3DGS (gsplat, 5k iters, 320 px, random init), synthetic textured people; recalibrate for other setups"},
          open("planner_calibration.json", "w"), indent=1)
json.dump(rows, open("planner_calibration_rows.json", "w"))
