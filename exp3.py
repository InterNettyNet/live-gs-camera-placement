# Experiment 3 (stage): audience only in front 180 deg. Full ring vs front-arc ring vs annealing.
import json, os, time
import numpy as np
import proxy, train

FIT = [f"data3/f{i}" for i in range(8)]
EVAL = [f"data3/f{i}" for i in range(8, 15)]
NS, OUT = [4, 6, 8, 12], "results_exp3.jsonl"

if os.path.exists("layouts_exp3.json"):
    layouts = json.load(open("layouts_exp3.json"))
else:
    fast = proxy.Fast([dict(np.load(f"{s}/meta.npz")) for s in FIT], proxy.FRONT)
    layouts = {}
    for n in NS:
        t = time.time()
        r360, r180 = proxy.ring(n), proxy.ring_front(n)
        sa = max((proxy.anneal(fast, s0) for s0 in (r360, r180)), key=lambda x: x[1])
        layouts.update({f"ring360_{n}": r360, f"ring180_{n}": r180, f"sa_{n}": sa[0]})
        print(f"N={n} cvar ring360={fast.cvar(r360):.3f} ring180={fast.cvar(r180):.3f} sa={sa[1]:.3f} {sa[0]} ({time.time()-t:.0f}s)", flush=True)
    json.dump(layouts, open("layouts_exp3.json", "w"))

done = {(r["frame"], r["layout"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
for fd in EVAL:
    m, data = dict(np.load(f"{fd}/meta.npz")), train.load(fd)
    for name, S in layouts.items():
        if (fd, name) in done:
            continue
        r = train.train_eval(fd, S, iters=5000, seed=0, data=data)
        r.update(frame=fd, layout=name, n=len(S), cams=S, proxy=proxy.score(m, S).tolist())
        open(OUT, "a").write(json.dumps(r) + "\n")
        print(fd, name, f"{np.mean(r['psnr_fg']):.2f}", flush=True)
