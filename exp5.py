# Experiment 5: real 360-degree capture (CMU Panoptic, prep_panoptic.py). 24 candidate dome cameras, 7 held-out
# viewers. The proxy's geometry comes from the released 3D skeleton (no reconstruction from all cameras).
# Layouts per N: SPREAD (scene-free rule: farthest-point sampling of viewing directions), 2 random, and Q-annealed
# (swap moves over the 24 candidates, 48 virtual viewers, fit states f0-3). Trained on f4-7 with triangulated init
# from the selected cameras only. python exp5.py data_panoptic
import json, os, sys
import numpy as np
from scipy.spatial import cKDTree
import proxy, proxy2, train

D = sys.argv[1]
FIT, EVAL = [f"{D}/f{i}" for i in range(4)], [f"{D}/f{i}" for i in range(4, 8)]
NS, OUT, LAY = [4, 6, 8, 12], f"results_exp5.jsonl", "layouts_exp5.json"


def spread(c2w, n):
    """Farthest-point sampling of camera viewing directions (start: first candidate)."""
    d = c2w[:, :3, 2]; S = [0]
    while len(S) < n:
        S.append(int(np.argmax(np.min(1 - d @ d[S].T, axis=1))))
    return sorted(S)


def init(m, S, pairs, n_rand=20000):
    """Triangulated points of the selected pairs near the subject (within 15 cm of the skeleton surface) + uniform
    random points in the subject's box (+30 cm), like the synthetic runs' random init in the capture region."""
    pp = dict(np.load(pairs)); P, C = [np.zeros((0, 3), np.float32)], [np.zeros((0, 3), np.float32)]
    for i in S:
        for j in S:
            if i < j and f"p_{i}_{j}" in pp:
                x = pp[f"p_{i}_{j}"]; k = cKDTree(m["pts"]).query(x)[0] < 0.15
                P.append(x[k]); C.append(pp[f"c_{i}_{j}"][k])
    lo, hi = m["pts"].min(0) - 0.3, m["pts"].max(0) + 0.3
    P.append(np.random.default_rng(0).uniform(lo, hi, (n_rand, 3)).astype(np.float32)); C.append(np.zeros((n_rand, 3), np.float32) + 0.5)
    return np.concatenate(P), np.concatenate(C), 0.02


if os.path.exists(LAY):
    layouts = json.load(open(LAY))
else:
    ms = [dict(np.load(f"{s}/meta.npz")) for s in FIT]
    fq, nc = proxy2.Fast(ms, "opt"), len(ms[0]["cand_c2w"])
    layouts = {}
    for n in NS:
        layouts[f"spread_{n}"] = spread(ms[0]["cand_c2w"], n)
        for k in (1, 2):
            layouts[f"random{k}_{n}"] = sorted(np.random.default_rng(100 * k + n).choice(nc, n, replace=False).tolist())
        S, J = proxy.anneal(fq, layouts[f"spread_{n}"], iters=2000, pool=list(range(nc)))
        layouts[f"sa_{n}"] = S
        print(f"N={n}: cvar spread {fq.cvar(layouts[f'spread_{n}']):.3f} -> sa {J:.3f} {S}", flush=True)
    json.dump(layouts, open(LAY, "w"))

def ring(c2w, n, offset=0.0):
    """Practitioner rule: n cameras at evenly spaced azimuths around the dome centre, each slot taking the unused
    candidate nearest in azimuth, ties broken by height closest to 1.5 m (chest/head level)."""
    C = c2w[:, :3, 3]; ctr = C.mean(0); az = np.degrees(np.arctan2(C[:, 2] - ctr[2], C[:, 0] - ctr[0])); S = []
    for k in range(n):
        t = az[0] + offset + 360 * k / n
        cost = np.abs((az - t + 180) % 360 - 180) + 10 * np.abs(-C[:, 1] - 1.5)  # 10 deg per metre of height
        cost[S] = np.inf; S.append(int(np.argmin(cost)))
    return sorted(S)


m0 = dict(np.load(f"{FIT[0]}/meta.npz"))
for n in NS:
    for tag, off in (("ring", 0.0), ("ringb", 180.0 / n)):
        layouts.setdefault(f"{tag}_{n}", ring(m0["cand_c2w"], n, off))
json.dump(layouts, open(LAY, "w"))

done = {(r["frame"], r["layout"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
for fd in EVAL:
    m, data = dict(np.load(f"{fd}/meta.npz")), train.load(fd)
    fq = proxy2.Fast([m], "test", npts=0)
    for name, S in layouts.items():
        if (fd, name) in done:
            continue
        r = train.train_eval(fd, S, iters=7000, seed=0, data=data, init=init(m, S, f"{fd}/pairs.npz"))
        r.update(frame=fd, layout=name, n=len(S), cams=S, proxy=fq.views(S).tolist())
        open(OUT, "a").write(json.dumps(r) + "\n")
        print(fd, name, f"{np.mean(r['psnr_fg']):.2f}", flush=True)
