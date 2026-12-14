# Train the planner's final recommendations (arc-corrected calibration, margin 0) on the fresh states,
# plus the all-around ring at 12 to locate the measured minimum there.
import json, os
import numpy as np
import proxy, train

OUT = "results_planner_val.jsonl"
done = {(r["case"], r["frame"], tuple(r["cams"])) for r in map(json.loads, open(OUT))}
jobs = []
for case, pj, states in (("stage", "plan_stage.json", "data4"), ("arena", "plan_arena.json", "data5")):
    P = json.load(open(pj))
    for k in ("arc_ring", "optimized"):
        r = P["best"][k]
        jobs.append((case, states, k, r["n"], r["cams"], r["pred_mean"], r["pred_p10"]))
jobs.append(("arena", "data5", "ring360", 12, proxy.ring(12), None, None))
for case, st, lay, n, S, pm, p10 in jobs:
    for i in range(6):
        fd = f"{st}/f{i}"
        if (case, fd, tuple(S)) in done:
            continue
        res = train.train_eval(fd, S, iters=5000, seed=0, data=train.load(fd))
        res.update(case=case, frame=fd, layout=lay, n=n, cams=S, pred_mean=pm, pred_p10=p10, final=True)
        open(OUT, "a").write(json.dumps(res) + "\n"); done.add((case, fd, tuple(S)))
        print(case, fd, lay, n, f"meas={np.mean(res['psnr_fg']):.2f} pred={pm}", flush=True)
