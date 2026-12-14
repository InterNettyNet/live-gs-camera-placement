# Held-out check: greedy placement chosen on the OTHER two motion states and viewer views 0-14,
# evaluated on the held-out state and viewer views 15-29 (compared with ring/random on the same views).
import json, time
import numpy as np
import proxy, train
NS, FRAMES, ITERS = [4, 6, 8, 12, 16, 24], ["data/f0", "data/f1", "data/f2"], 5000
metas = [dict(np.load(f"{f}/meta.npz")) for f in FRAMES]

FIT, EVAL = slice(0, 15), slice(15, 30)
for k, fd in enumerate(FRAMES):
    fit = []
    for i, m in enumerate(metas):
        if i != k:
            m2 = dict(m); m2["vis_test"] = m["vis_test"].copy(); m2["vis_test"][:, EVAL] = False
            fit.append(m2)
    order = proxy.greedy(fit, max(NS))
    data = train.load(fd)
    for n in NS:
        t = time.time()
        r = train.train_eval(fd, order[:n], iters=ITERS, data=data)
        r.update(frame=fd, layout=f"greedyHO_{n}", n=n, cams=order[:n], proxy=proxy.score(metas[k], order[:n]).tolist(), sec=time.time() - t)
        open("results_heldout.jsonl", "a").write(json.dumps(r) + "\n")
        print(fd, n, f"{np.mean(r['psnr_fg'][EVAL]):.2f}", flush=True)
