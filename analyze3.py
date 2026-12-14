import json, numpy as np
from collections import defaultdict
from scipy.stats import spearmanr, wilcoxon
R = [json.loads(l) for l in open("results_exp3.jsonl")]
st, allv = defaultdict(dict), defaultdict(list)
for r in R:
    k = r["layout"].split("_")[0]
    st[(k, r["n"])][r["frame"]] = np.mean(r["psnr_fg"]); allv[(k, r["n"])] += r["psnr_fg"]
ns, ks = sorted({r["n"] for r in R}), ["ring360", "ring180", "sa"]
print("mean / p10 psnr_fg over 7 held-out states x 30 front viewers")
for k in ks:
    print(f"{k:8s}" + "".join(f"{np.mean(allv[(k,n)]):7.2f}/{np.quantile(allv[(k,n)], .1):5.2f}" for n in ns if (k, n) in allv))
for n in ns:
    for k in ("ring180", "ring360"):
        f = [x for x in st[("sa", n)] if x in st[(k, n)]]
        d = [st[("sa", n)][x] - st[(k, n)][x] for x in f]
        if len(d) >= 2:
            print(f"N={n:2d} sa - {k}: {np.mean(d):+.2f}+-{np.std(d, ddof=1)/np.sqrt(len(d)):.2f} wins {sum(x > 0 for x in d)}/{len(d)}"
                  + (f" p={wilcoxon(d).pvalue:.3f}" if len(d) >= 5 else ""))
for thr in (22, 24, 25, 26, 27):
    print("mean >=", thr, {k: next((n for n in ns if (k, n) in allv and np.mean(allv[(k, n)]) >= thr), None) for k in ks})
x = [np.mean(r["proxy"]) for r in R]; y = [np.mean(r["psnr_fg"]) for r in R]
print(f"proxy vs psnr per run: spearman={spearmanr(x, y)[0]:.3f}")
