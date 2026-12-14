# 5k vs 15k iterations on the stage layouts: does the ranking (and the SA gain) survive longer training?
import json
from collections import defaultdict
import numpy as np

R = defaultdict(dict)
for r in map(json.loads, open("results_reverify.jsonl")):
    R[(r["frame"], r["layout"])][r["iters"]] = {k: float(np.mean(r[k])) for k in ("psnr_fg", "psnr", "ssim", "lpips")}
out = {"rows": [], "summary": {}}
for (fr, lay), d in sorted(R.items()):
    if 5000 in d and 15000 in d:
        out["rows"].append(dict(frame=fr, layout=lay, **{f"{k}_{it // 1000}k": round(d[it][k], 3) for it in (5000, 15000) for k in d[it]}))
rows = out["rows"]
dl = [r["psnr_fg_15k"] - r["psnr_fg_5k"] for r in rows]
out["summary"]["delta_psnr_fg_mean"], out["summary"]["delta_psnr_fg_absmax"] = round(float(np.mean(dl)), 3), round(float(np.max(np.abs(dl))), 3)
# ranking agreement among the three layouts per (frame, N), for every metric
agree = defaultdict(lambda: [0, 0])
gain = defaultdict(list)
for fr in {r["frame"] for r in rows}:
    for n in (4, 8):
        g = {r["layout"].split("_")[0]: r for r in rows if r["frame"] == fr and r["layout"].endswith(f"_{n}")}
        if len(g) < 3:
            continue
        for k, sgn in (("psnr_fg", 1), ("psnr", 1), ("ssim", 1), ("lpips", -1)):
            rk = lambda it: sorted(g, key=lambda x: -sgn * g[x][f"{k}_{it}"])
            agree[k][0] += rk("5k") == rk("15k"); agree[k][1] += 1
        for it in ("5k", "15k"):
            gain[f"sa-ring360_{it}"].append(g["sa"][f"psnr_fg_{it}"] - g["ring360"][f"psnr_fg_{it}"])
            gain[f"sa-ring180_{it}"].append(g["sa"][f"psnr_fg_{it}"] - g["ring180"][f"psnr_fg_{it}"])
out["summary"]["ranking_same_5k_15k"] = {k: f"{a}/{b}" for k, (a, b) in agree.items()}
out["summary"]["gains"] = {k: [round(x, 2) for x in v] for k, v in gain.items()}
# do PSNR_fg, LPIPS and SSIM rank the 3 layouts the same way (15k)?
json.dump(out, open("reverify_summary.json", "w"), indent=1)
print(json.dumps(out["summary"], indent=1))
