# Real data: repeat each layout (N=6,8,12) with seed 1 to measure seed-to-seed variation.
import json, os
import numpy as np
import train, real_init

D, OUT = "data_real", "results_real.jsonl"
data = train.load(D); m = data[0]
R = [json.loads(l) for l in open(OUT)]
# reproducibility check of the restored training code against a stored seed-0 run
ref = next(r for r in R if r["layout"] == "cluster_6" and r.get("seed", 0) == 0)
chk = train.train_eval(D, ref["cams"], iters=10000, seed=0, data=data, init=real_init.init_for(m, ref["cams"]))
print("check cluster_6 seed0:", round(np.mean(chk["psnr"]), 2), "stored", round(np.mean(ref["psnr"]), 2), flush=True)
done = {(r["layout"], r.get("seed", 0)) for r in R}
for r0 in [r for r in R if r["n"] in (6, 8, 12) and r.get("seed", 0) == 0]:
    for seed in (1,):
        if (r0["layout"], seed) in done:
            continue
        r = train.train_eval(D, r0["cams"], iters=10000, seed=seed, data=data, with_lpips=True, init=real_init.init_for(m, r0["cams"]))
        r.update(layout=r0["layout"], n=r0["n"], cams=r0["cams"], seed=seed, proxy=r0.get("proxy"))
        open(OUT, "a").write(json.dumps(r) + "\n")
        print(r0["layout"], seed, f"psnr={np.mean(r['psnr']):.2f}", flush=True)
