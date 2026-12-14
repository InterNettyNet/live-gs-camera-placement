# Re-verification of the stage result: 3x longer training (15k iters) + LPIPS, against the 5k-iter runs.
import json, os
import numpy as np
import proxy, train

L = json.load(open("layouts_exp3.json"))
STATES, NS, OUT = ["data3/f8", "data3/f9"], [4, 8], "results_reverify.jsonl"
done = {(r["frame"], r["layout"], r["iters"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
for fd in STATES:
    data = train.load(fd)
    for n in NS:
        for k in ("ring360", "ring180", "sa"):
            for it in (5000, 15000):
                name = f"{k}_{n}"
                if (fd, name, it) in done:
                    continue
                r = train.train_eval(fd, L[name], iters=it, seed=0, data=data, with_lpips=True)
                r.update(frame=fd, layout=name, n=n, cams=L[name])
                open(OUT, "a").write(json.dumps(r) + "\n")
                print(fd, name, it, f"psnr_fg={np.mean(r['psnr_fg']):.2f} lpips={np.mean(r['lpips']):.3f}", flush=True)
