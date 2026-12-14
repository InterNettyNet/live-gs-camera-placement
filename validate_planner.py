# End-to-end check of planner.py on motion states rendered after calibration (data4: stage, data5: all-around):
# train every layout the planner proposed around its answer and compare predicted with measured PSNR.
import json, os, sys
import numpy as np
import train

CASES = {"stage": ("plan_stage.json", [f"data4/f{i}" for i in range(6)]),
         "arena": ("plan_arena.json", [f"data5/f{i}" for i in range(6)])}
OUT = "results_planner_val.jsonl"
done = {(r["case"], r["frame"], r["layout"], r["n"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
for case, (pj, states) in CASES.items():
    P = json.load(open(pj))
    n_opt = P["best"]["optimized"]["n"]
    rows = [r for r in P["all"] if (r["layout"] != "ring360" and n_opt - 2 <= r["n"] <= n_opt + 1)
            or (r["layout"] == "ring360" and r["n"] in (n_opt, P["best"]["ring360"]["n"]))]
    seen = set(); rows = [r for r in rows if not (tuple(r["cams"]) in seen or seen.add(tuple(r["cams"])))]  # same cams once
    for fd in states:
        data = train.load(fd)
        for r in rows:
            if (case, fd, r["layout"], r["n"]) in done:
                continue
            res = train.train_eval(fd, r["cams"], iters=5000, seed=0, data=data)
            res.update(case=case, frame=fd, layout=r["layout"], n=r["n"], cams=r["cams"], pred_mean=r["pred_mean"], pred_p10=r["pred_p10"])
            open(OUT, "a").write(json.dumps(res) + "\n")
            print(case, fd, r["layout"], r["n"], f"pred={r['pred_mean']} meas={np.mean(res['psnr_fg']):.2f}", flush=True)
