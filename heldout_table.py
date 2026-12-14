import json, numpy as np
from collections import defaultdict
E = slice(15, 30)
R = [json.loads(l) for f in ("results.jsonl", "results_heldout.jsonl") for l in open(f)]
fam = lambda r: r["layout"].split("_")[0].rstrip("12")
by = defaultdict(list)
for r in R: by[(fam(r), r["n"])] += r["psnr_fg"][E]
ns = [4, 6, 8, 12, 16, 24]; F = ["ring", "random", "greedy", "greedyHO"]
print("held-out viewers 15-29, all 3 states: mean/p10 psnr_fg")
for f in F: print(f"{f:9s}" + "".join(f"{np.mean(by[(f,n)]):6.2f}/{np.quantile(by[(f,n)],.1):5.2f} " for n in ns))
for thr in (24, 25, 26, 27, 28):
    print("mean>=", thr, {f: next((n for n in ns if np.mean(by[(f, n)]) >= thr), None) for f in F})
for thr in (21, 22, 24, 25):
    print("p10>=", thr, {f: next((n for n in ns if np.quantile(by[(f, n)], .1) >= thr), None) for f in F})
