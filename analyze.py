# Summarise results.jsonl: quality vs N per layout, min N for a target, proxy-quality correlation.
import json, sys
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr, pearsonr

R = [json.loads(l) for l in open("results.jsonl")]
EPS = float(sys.argv[1]) if len(sys.argv) > 1 else 27.0
Q = 0.1  # quality target on the 10th percentile over (motion state x viewer position)

fam = lambda r: r["layout"].split("_")[0].rstrip("12")
by = defaultdict(list)  # (family, n) -> per-view psnr_fg over all frames (random seeds pooled)
for r in R:
    by[(fam(r), r["n"])] += r["psnr_fg"]

ns = sorted({r["n"] for r in R})
print(f"psnr_fg mean / p10 over 3 states x 30 viewer positions  (target p10 >= {EPS} dB)")
print("layout   " + "".join(f"{n:>13d}" for n in ns))
for f in ["ring", "random", "greedy"]:
    print(f"{f:8s} " + "".join(f"{np.mean(by[(f,n)]):6.2f}/{np.quantile(by[(f,n)],Q):5.2f} " if (f, n) in by else " " * 13 for n in ns))
    ok = [n for n in ns if (f, n) in by and np.quantile(by[(f, n)], Q) >= EPS]
    print(f"         -> min N = {ok[0] if ok else '>' + str(ns[-1])}")

x = np.concatenate([r["proxy"] for r in R]); y = np.concatenate([r["psnr_fg"] for r in R])
print(f"\nper-view proxy vs psnr_fg: spearman={spearmanr(x, y)[0]:.3f} pearson={pearsonr(x, y)[0]:.3f} (n={len(x)})")
xm = [np.mean(r["proxy"]) for r in R]; ym = [np.mean(r["psnr_fg"]) for r in R]
print(f"per-run  proxy vs psnr_fg: spearman={spearmanr(xm, ym)[0]:.3f} (n={len(xm)})")
# within fixed N: does the proxy rank layouts correctly? (the part that matters for placement)
rho = [spearmanr([np.mean(r["proxy"]) for r in g], [np.mean(r["psnr_fg"]) for r in g])[0]
       for n in ns for fr in {r["frame"] for r in R}
       if len(g := [r for r in R if r["n"] == n and r["frame"] == fr]) >= 3]
print(f"within same N & state: mean spearman={np.nanmean(rho):.3f} over {len(rho)} groups")
