import json, numpy as np
from collections import defaultdict
from scipy.stats import spearmanr, wilcoxon
E = slice(15, 30)
R = [json.loads(l) for l in open("results_exp2.jsonl")]
v, allv = defaultdict(list), defaultdict(list)  # (layout, frame) -> per-seed mean; layout -> all per-view values
for r in R:
    v[(r["layout"], r["frame"])].append(np.mean(r["psnr_fg"][E])); allv[r["layout"]] += r["psnr_fg"][E]
frames = sorted({r["frame"] for r in R})
print("seed noise: mean std over (layout,state) =", f"{np.mean([np.std(x, ddof=1) for x in v.values() if len(x) > 1]):.2f} dB")
for n in sorted({r["n"] for r in R}):
    for k in ("sa", "sad"):
        d = [np.mean(v[(f"{k}_{n}", f)]) - np.mean(v[(f"ring_{n}", f)]) for f in frames if (f"{k}_{n}", f) in v]
        if len(d) < 2:
            continue
        p = wilcoxon(d).pvalue if len(d) >= 5 else float("nan")
        q = lambda L: np.quantile(allv[f"{L}_{n}"], .1)
        print(f"N={n:2d} {k:3s} ring={np.mean(allv[f'ring_{n}']):.2f} {k}={np.mean(allv[f'{k}_{n}']):.2f} "
              f"diff={np.mean(d):+.2f}+-{np.std(d, ddof=1) / np.sqrt(len(d)):.2f} wins {sum(x > 0 for x in d)}/{len(d)} p={p:.3f} "
              f"p10 ring={q('ring'):.2f} {k}={q(k):.2f}")
x = [np.mean(r["proxy"][E]) for r in R]; y = [np.mean(r["psnr_fg"][E]) for r in R]
print(f"proxy vs psnr per run: spearman={spearmanr(x, y)[0]:.3f}")
