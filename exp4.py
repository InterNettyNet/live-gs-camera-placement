# Experiment 4: a placement space with room to optimise (3 radii x 2 heights x 24 azimuths = 144 candidates),
# full 360-degree audience. data6 = 2 people uniform in the disc, data7 = up to 3 people crowded on one side.
# Rules (scene-free): evenly spaced ring on each radius. Optimised: annealing on Q or Q_res (48 optimiser viewers,
# 8 fit states). Every layout is trained on the 7 held-out states and scored on their 30 test viewers.
# python exp4.py data6|data7 [layouts-only]
import json, os, sys, time
import numpy as np
import proxy, proxy2, train

D = sys.argv[1]
FIT, EVAL = [f"{D}/f{i}" for i in range(8)], [f"{D}/f{i}" for i in range(8, 15)]
NS, OUT, LAY = [4, 6, 8], f"results_exp4_{D}.jsonl", f"layouts_exp4_{D}.json"

if os.path.exists(LAY):
    layouts = json.load(open(LAY))
else:
    ms = [dict(np.load(f"{s}/meta.npz")) for s in FIT]
    fq, fr = proxy2.Fast(ms, "opt"), proxy2.Fast(ms, "opt", res=True)
    layouts = {}
    for n in NS:
        rings = {ri: proxy2.ring(n, ri) for ri in range(3)}
        layouts.update({f"ring_r{ri}_{n}": S for ri, S in rings.items()})
        layouts[f"random1_{n}"] = sorted(np.random.default_rng(n).choice(6 * proxy2.N_AZ, n, replace=False).tolist())
        for tag, f in (("saq", fq), ("saqr", fr)):
            t = time.time()
            s0 = max(rings.values(), key=f.cvar)                       # start from the best ring under this objective
            S, J = proxy.anneal(f, s0, iters=2000, n_az=proxy2.N_AZ, n_h=6)
            layouts[f"{tag}_{n}"] = S
            print(f"N={n} {tag}: cvar {f.cvar(s0):.3f} -> {J:.3f} {proxy2.describe(S)} ({time.time() - t:.0f}s)", flush=True)
    json.dump(layouts, open(LAY, "w"))
if len(sys.argv) > 2:
    sys.exit()

done = {(r["frame"], r["layout"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
for fd in EVAL:
    m, data = dict(np.load(f"{fd}/meta.npz")), train.load(fd)
    fq, fr = proxy2.Fast([m], "test", npts=0), proxy2.Fast([m], "test", res=True, npts=0)
    for name, S in layouts.items():
        if (fd, name) in done:
            continue
        r = train.train_eval(fd, S, iters=5000, seed=0, data=data)
        r.update(frame=fd, layout=name, n=len(S), cams=S, proxy=fq.views(S).tolist(), proxy_res=fr.views(S).tolist())
        open(OUT, "a").write(json.dumps(r) + "\n")
        print(fd, name, f"{np.mean(r['psnr_fg']):.2f}", flush=True)
