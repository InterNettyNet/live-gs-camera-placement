# Experiment 2: ring vs simulated annealing (robust CVaR objective) on held-out motion states and viewers,
# 3 training seeds each.
import json, os, time
import numpy as np
import proxy, train

FIT_STATES = [f"data2/f{i}" for i in range(8)]
EVAL_STATES = [f"data2/f{i}" for i in range(8, 12)] + ["data/f0", "data/f1", "data/f2"]
import sys
FIT_V = "cand" if "dense" in sys.argv else slice(0, 15)
EVAL_V = slice(15, 30)
NS, SEEDS = [6, 8, 12], [0, 1, 2]
TAG = "sad" if FIT_V == "cand" else "sa"
OUT = "results_exp2.jsonl"

fast = proxy.Fast([dict(np.load(f"{s}/meta.npz")) for s in FIT_STATES], FIT_V)
layouts = {}
for n in NS:
    t = time.time()
    S, J = proxy.anneal(fast, proxy.ring(n))
    layouts[f"ring_{n}"], layouts[f"{TAG}_{n}"] = proxy.ring(n), S
    print(f"N={n} ring cvar={fast.cvar(proxy.ring(n)):.3f} -> sa cvar={J:.3f} {S} ({time.time()-t:.0f}s)", flush=True)
json.dump(layouts, open(f"layouts_{TAG}.json", "w"))

done = {(r["frame"], r["layout"], r["seed"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
for fd in EVAL_STATES:
    m, data = dict(np.load(f"{fd}/meta.npz")), train.load(fd)
    for name, S in layouts.items():
        for seed in SEEDS:
            if (fd, name, seed) in done:
                continue
            r = train.train_eval(fd, S, iters=5000, seed=seed, data=data)
            r.update(frame=fd, layout=name, n=len(S), seed=seed, cams=S, proxy=proxy.score(m, S).tolist())
            open(OUT, "a").write(json.dumps(r) + "\n")
            print(fd, name, seed, f"{np.mean(r['psnr_fg'][EVAL_V]):.2f}", flush=True)
