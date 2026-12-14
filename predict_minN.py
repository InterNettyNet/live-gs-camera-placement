# Can the training-free proxy predict the minimum camera count? Calibrate proxy -> PSNR_fg on one setting,
# predict the other setting's quality curve and minimum N, compare with the trained truth.
import json
from collections import defaultdict
import numpy as np
from proxy_ablation import load_runs

runs = [r for r in load_runs() if "proxy" in r]
for r in runs:
    r["x"] = float(np.mean(np.array(r["proxy"])[r["E"]]))
sym = [r for r in runs if r["exp"] != "results_exp3.jsonl"]
stage = [r for r in runs if r["exp"] == "results_exp3.jsonl"]


def fit(rs, deg=2):
    return np.polyfit([r["x"] for r in rs], [r["y"] for r in rs], deg)


def curves(rs, coef):
    """Per (layout family, N): true mean PSNR and predicted mean PSNR (prediction per run, then averaged)."""
    d = defaultdict(lambda: [[], []])
    for r in rs:
        fam = r["layout"].split("_")[0].rstrip("12")
        d[(fam, r["n"])][0].append(r["y"]); d[(fam, r["n"])][1].append(np.polyval(coef, r["x"]))
    return {k: (np.mean(v[0]), np.mean(v[1])) for k, v in d.items()}


out = {}
for name, tr, te in (("sym->stage", sym, stage), ("stage->sym", stage, sym)):
    c = fit(tr)
    cv = curves(te, c)
    err = [abs(np.polyval(c, r["x"]) - r["y"]) for r in te]
    fams = sorted({k[0] for k in cv})
    res = {"mae_run_db": float(np.mean(err)), "mae_curve_db": float(np.mean([abs(a - b) for a, b in cv.values()])), "minN": {}}
    print(f"{name}: per-run MAE={res['mae_run_db']:.2f} dB, per-(layout,N) MAE={res['mae_curve_db']:.2f} dB")
    agree = tot = 0
    for thr in (22, 24, 25, 26, 27):
        for f in fams:
            ns = sorted(n for (g, n) in cv if g == f)
            t = next((n for n in ns if cv[(f, n)][0] >= thr), None)
            p = next((n for n in ns if cv[(f, n)][1] >= thr), None)
            res["minN"][f"{f}@{thr}"] = [t, p]
            tot += 1; agree += t == p
            print(f"   {f:8s} target {thr} dB: true min N={t}, predicted={p}")
    res["minN_agree"] = f"{agree}/{tot}"
    print(f"   exact agreement {agree}/{tot}")
    out[name] = res
json.dump(out, open("predict_minN.json", "w"), indent=1)
