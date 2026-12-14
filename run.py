# Experiment B (preliminary): quality vs camera count and layout, plus proxy for every run.
import json, os, sys, time
import numpy as np
import proxy, train

NS = [4, 6, 8, 12, 16, 24]
FRAMES = ["data/f0", "data/f1", "data/f2"]
OUT = "results.jsonl"
ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 5000

metas = [dict(np.load(f"{f}/meta.npz")) for f in FRAMES]
g = greedy_order = proxy.greedy(metas, max(NS))
layouts = {}
for n in NS:
    layouts[f"ring_{n}"] = proxy.ring(n)
    layouts[f"greedy_{n}"] = g[:n]
    for s in (1, 2):
        layouts[f"random{s}_{n}"] = proxy.random_layout(n, s)

done = set()
if os.path.exists(OUT):
    done = {(r["frame"], r["layout"]) for r in map(json.loads, open(OUT))}
for fd, m in zip(FRAMES, metas):
    data = train.load(fd)
    for name, S in layouts.items():
        if (fd, name) in done:
            continue
        t = time.time()
        r = train.train_eval(fd, S, iters=ITERS, data=data)
        r.update(frame=fd, layout=name, n=len(S), cams=S, proxy=proxy.score(m, S).tolist(), sec=time.time() - t)
        open(OUT, "a").write(json.dumps(r) + "\n")
        print(f"{fd} {name:12s} psnr_fg={np.mean(r['psnr_fg']):.2f} proxy={np.mean(r['proxy']):.3f} {r['sec']:.0f}s", flush=True)
