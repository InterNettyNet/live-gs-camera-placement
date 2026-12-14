# Real data (N3DV cook_spinach): layout families per N (mean over seeds), seed spread, and which training-free
# quantity tracks the measured PSNR: proxy Q (at the test views), triangulated init points, number of cameras.
import json
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
import real_init

m = dict(np.load("data_real/meta.npz"))
R = [json.loads(l) for l in open("results_real.jsonl")]
by = defaultdict(list)
for r in R:
    by[r["layout"]].append(r)
out = {"all16": {k: round(float(np.mean(by["all_16"][0][k])), 3) for k in ("psnr", "ssim", "lpips")}}
lay = []
for k, rs in by.items():
    if k == "all_16":
        continue
    S = rs[0]["cams"]
    lay.append(dict(layout=k, fam=k.split("_")[0].rstrip("123"), n=rs[0]["n"], cams=S, seeds=len(rs),
                    psnr=float(np.mean([np.mean(r["psnr"]) for r in rs])), lpips=float(np.mean([np.mean(r["lpips"]) for r in rs])),
                    ssim=float(np.mean([np.mean(r["ssim"]) for r in rs])), q=float(np.mean(rs[0]["proxy"])),
                    init_pts=len(real_init.init_for(m, S)[0])))
sd = [abs(np.mean(a["psnr"]) - np.mean(b["psnr"])) / np.sqrt(2) for rs in by.values() if len(rs) >= 2 for a, b in [rs[:2]]]
out["seed_sd_est"] = round(float(np.sqrt(np.mean(np.square(sd)))), 3)
out["families"] = {}
for n in (4, 6, 8, 12):
    rr = [x for x in lay if x["n"] == n]
    fam = defaultdict(list)
    for x in rr:
        fam[x["fam"]].append(x)
    out["families"][n] = {f: dict(psnr=round(np.mean([x["psnr"] for x in v]), 2), lpips=round(np.mean([x["lpips"] for x in v]), 3),
                                  ssim=round(np.mean([x["ssim"] for x in v]), 3)) for f, v in fam.items()}
    out["families"][n]["spearman_within_n"] = {k: round(float(spearmanr([x["psnr"] for x in rr], [x[k] for x in rr])[0]), 2) for k in ("q", "init_pts")}
pool = [x for x in lay]
out["spearman_pooled"] = {k: round(float(spearmanr([x["psnr"] for x in pool], [x[k] for x in pool])[0]), 3) for k in ("q", "init_pts", "n")}
out["layouts"] = lay
json.dump(out, open("real_summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "layouts"}, indent=1))
