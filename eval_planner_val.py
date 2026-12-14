# Planner predictions vs measured PSNR on the fresh states (data4/data5): the stored predictions (quadratic
# calibration, used when the layouts were chosen) and the arc-corrected calibration (planner_calibration.json).
import json
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
import planner

V = {"stage": planner.Venue(arc=180), "arena": planner.Venue(arc=360)}
F = {k: planner.ViewerFast(v.metas(seed=0)) for k, v in V.items()}  # same states as plan()
cal = planner.Calibration()
g = defaultdict(list)
for r in map(json.loads, open("results_planner_val.jsonl")):
    lay = "ring360" if r["case"] == "arena" and r["layout"] == "arc_ring" else r["layout"]  # on 360 deg the arc ring is the ring
    g[(r["case"], lay, r["n"], tuple(r["cams"]), r.get("pred_old", r["pred_mean"]) if not r.get("final") else None)].append(r["psnr_fg"])
rows = []
for (case, lay, n, S, old), ys in sorted(g.items()):
    new, new10 = cal(F[case].views(list(S)), V[case].arc)
    allv = np.concatenate(ys)
    rows.append(dict(case=case, layout=lay, n=n, cams=list(S), pred_old=old, pred_new=round(new, 2), pred_p10=round(new10, 2),
                     meas=round(float(np.mean([np.mean(y) for y in ys])), 2), meas_p10=round(float(np.quantile(allv, 0.1)), 2),
                     state_sd=round(float(np.std([np.mean(y) for y in ys])), 2), n_states=len(ys)))
out = {"rows": rows}
for k in ("pred_old", "pred_new"):
    e = [r[k] - r["meas"] for r in rows if r[k] is not None]
    out[k] = dict(bias=round(float(np.mean(e)), 2), mae=round(float(np.mean(np.abs(e))), 2),
                  spearman=round(float(spearmanr(*zip(*[(r[k], r["meas"]) for r in rows if r[k] is not None]))[0]), 3))
e = [r["pred_p10"] - r["meas_p10"] for r in rows]
out["p10"] = dict(bias=round(float(np.mean(e)), 2), mae=round(float(np.mean(np.abs(e))), 2))
# minimum N for a target, measured vs predicted, per (case, layout family) over the N values trained
for k in ("pred_old", "pred_new"):
    res = []
    for case in ("stage", "arena"):
        for lay in {r["layout"] for r in rows if r["case"] == case}:
            rr = sorted([r for r in rows if r["case"] == case and r["layout"] == lay], key=lambda r: r["n"])
            if k == "pred_old":
                rr = [r for r in rr if r[k] is not None]
            if len(rr) < 3:
                continue
            for t in (23, 24, 25, 26):
                m = next((r["n"] for r in rr if r["meas"] >= t), None); p = next((r["n"] for r in rr if r[k] is not None and r[k] >= t), None)
                res.append(dict(case=case, layout=lay, target=t, meas=m, pred=p))
    out[f"minN_{k}"] = res
    out[f"minN_exact_{k}"] = f"{sum(x['meas'] == x['pred'] for x in res)}/{len(res)}"
json.dump(out, open("planner_val_summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if not k.startswith("minN_p") and k != "rows"}, indent=1))
for r in rows: print(r["case"], r["layout"], r["n"], "old", r["pred_old"], "new", r["pred_new"], "meas", r["meas"], "sd", r["state_sd"])
