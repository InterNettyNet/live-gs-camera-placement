# Real-data validation (Neural 3D Video cook_spinach): quality vs camera count and layout on 5 held-out viewers,
# plus the training-free proxy computed from a geometry estimate.
import json, os
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
import proxy, train, real_init

D, OUT, ITERS = "data_real", "results_real.jsonl", 10000
data = train.load(D)
m = data[0]
if not os.path.exists(OUT):  # geometry must come from this run's setup, not an older one
    for k in ("pts", "vis_cand", "vis_test"):
        m.pop(k, None)
nc = len(m["cand_c2w"])

if "pts" not in m:  # geometry for the proxy: 3DGS on all candidates -> opaque centres + depth-tested visibility
    r, p = train.train_eval(D, list(range(nc)), iters=ITERS, data=data, with_lpips=True, return_model=True,
                            init=real_init.init_for(m, list(range(nc))))
    r.update(layout="all_16", n=nc, cams=list(range(nc)))
    open(OUT, "a").write(json.dumps(r) + "\n")
    print("all16", np.mean(r["psnr"]), flush=True)
    with torch.no_grad():
        op = torch.sigmoid(p["opacities"])
        idx = torch.nonzero(op > 0.5)[:, 0]
        idx = idx[torch.randperm(len(idx), generator=torch.Generator(device="cpu").manual_seed(0))[:8000].to(idx.device)]
        pts = p["means"][idx]
        H, W = data[1].shape[1:3]
        K = torch.tensor(m["K"], device="cuda")

        def vis(c2w):
            w2c = torch.linalg.inv(torch.tensor(c2w, device="cuda"))
            dep, _, _ = rasterization(p["means"], F.normalize(p["quats"], dim=-1), torch.exp(p["scales"]), op,
                                      torch.sigmoid(p["colors"]), w2c[None], K[None], W, H, render_mode="ED", packed=False)
            pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
            uv = (pc[:, :2] / pc[:, 2:3]) @ K[:2, :2].T + K[:2, 2]
            ok = (pc[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            u, v = uv[:, 0].long().clamp(0, W - 1), uv[:, 1].long().clamp(0, H - 1)
            return (ok & (pc[:, 2] <= dep[0, v, u, 0] * 1.03 + 0.02)).cpu().numpy()

        m["pts"] = pts.cpu().numpy()
        m["vis_cand"] = np.stack([vis(c) for c in m["cand_c2w"]], 1)
        m["vis_test"] = np.stack([vis(c) for c in m["test_c2w"]], 1)
    np.savez(f"{D}/meta.npz", **m)
    print("geometry points", len(pts), "mean visible frac", m["vis_cand"].mean().round(3), flush=True)

fast = proxy.Fast([m], list(range(nc)))  # dense viewer samples = the 16 candidate positions (not the test viewers)
layouts = {}
for n in [4, 6, 8, 12]:
    spread = sorted({int(round(x)) for x in np.linspace(0, nc - 1, n)})
    layouts[f"spread_{n}"] = spread
    layouts[f"cluster_{n}"] = list(range((nc - n) // 2, (nc - n) // 2 + n))
    for s in (1, 2, 3):
        layouts[f"random{s}_{n}"] = sorted(np.random.default_rng(s).choice(nc, n, replace=False).tolist())
    layouts[f"sa_{n}"] = proxy.anneal(fast, spread, pool=list(range(nc)))[0]
json.dump(layouts, open("layouts_real.json", "w"))

done = {r["layout"] for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
for name, S in layouts.items():
    if name in done:
        continue
    r = train.train_eval(D, S, iters=ITERS, data=data, with_lpips=True, init=real_init.init_for(m, S))
    r.update(layout=name, n=len(S), cams=S, proxy=proxy.score(m, S).tolist())
    open(OUT, "a").write(json.dumps(r) + "\n")
    print(name, S, f"psnr={np.mean(r['psnr']):.2f} lpips={np.mean(r['lpips']):.3f} proxy={np.mean(r['proxy']):.3f}", flush=True)
