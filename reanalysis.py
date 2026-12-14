# Re-analysis of experiments 1-3 against explicit baselines (no new training).
#  - unit = (experiment, state, layout), seeds averaged (no pseudo-replication); the planner check runs are left out
#  - primary metric: same-N pair accuracy (does the indicator order two layouts with the same camera count correctly?)
#    with a bootstrap CI over states; secondary: Spearman over all runs
#  - baselines: camera count, coverage, mean angle gap, and the scene-free RULE "cameras evenly spread over the
#    audience arc" scored as minus the largest azimuth gap inside that arc
#  - minimum-N prediction: Q calibration vs camera-count-only calibration
#  - placement: Q-annealed layouts vs the rule layouts (ring / front ring), per-state paired differences
import json, itertools, math
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
import proxy
from proxy_ablation import per_view, meta

EXPS = {"results.jsonl": slice(0, 30), "results_exp2.jsonl": slice(15, 30), "results_exp3.jsonl": slice(0, 30)}
STAGE = {"results_exp3.jsonl"}
rng = np.random.default_rng(0)


def max_gap(cams, stage):
    """Largest azimuth gap (deg) of the selected cameras over the audience arc (360, or -90..90 for the stage)."""
    az = sorted({(c % proxy.N_AZ) * 360 / proxy.N_AZ for c in cams})
    if not stage:
        return max((az[(i + 1) % len(az)] - az[i]) % 360 or 360 for i in range(len(az)))
    a = sorted(((x + 180) % 360) - 180 for x in az)            # -180..180
    a = [x for x in a if -90 <= x <= 90]
    if not a:
        return 180.0
    return max([a[0] + 90, 90 - a[-1]] + [a[i + 1] - a[i] for i in range(len(a) - 1)])


def units():
    acc = defaultdict(list)
    for fn, E in EXPS.items():
        for l in open(fn):
            r = json.loads(l)
            acc[(fn, r["frame"], r["layout"])].append((r, float(np.mean(r["psnr_fg"][E]))))
    out = []
    for (fn, fr, lay), rs in acc.items():
        r = rs[0][0]; m = meta(fr); E = EXPS[fn]; st = fn in STAGE
        x = {"n": r["n"], "rule(-maxgap)": -max_gap(r["cams"], st)}
        for k in ("proxy", "proxy_no_multi", "coverage2", "neg_angle"):
            x[k] = float(np.mean(per_view(m, r["cams"], k)[E]))
        out.append(dict(exp=fn, frame=fr, layout=lay, n=r["n"], cams=r["cams"], y=float(np.mean([y for _, y in rs])), seeds=len(rs), x=x))
    return out


def pair_acc(U, key, frames=None):
    g = defaultdict(list)
    for u in U:
        g[(u["exp"], u["frame"], u["n"])].append(u)
    ok = tot = 0.0
    for (e, f, n), us in g.items():
        w = frames.count((e, f)) if frames is not None else 1
        for a, b in itertools.combinations(us, 2):
            if abs(a["y"] - b["y"]) < 0.2:
                continue
            s = (a["x"][key] - b["x"][key]) * (a["y"] - b["y"])
            tot += w; ok += w * (1.0 if s > 0 else 0.5 if s == 0 else 0.0)
    return ok / max(tot, 1), int(tot)


def boot(U, key, B=2000):
    fr = sorted({(u["exp"], u["frame"]) for u in U})
    by = defaultdict(list)
    for e, f in fr:
        by[e].append((e, f))
    vals = []
    for _ in range(B):
        pick = [x for e in by for x in [by[e][i] for i in rng.integers(len(by[e]), size=len(by[e]))]]
        vals.append(pair_acc(U, key, pick)[0])
    return np.percentile(vals, [2.5, 97.5])


def minN(U):
    """Calibrate PSNR(indicator) on one setting (quadratic), predict the other's min N per (family, target)."""
    fam = lambda u: u["layout"].split("_")[0].rstrip("12")
    sym = [u for u in U if u["exp"] not in STAGE]; stg = [u for u in U if u["exp"] in STAGE]
    res = {}
    for key in ("proxy", "n"):
        for name, tr, te in (("sym->stage", sym, stg), ("stage->sym", stg, sym)):
            c = np.polyfit([u["x"][key] for u in tr], [u["y"] for u in tr], 2)
            cv = defaultdict(lambda: [[], []])
            for u in te:
                cv[(fam(u), u["n"])][0].append(u["y"]); cv[(fam(u), u["n"])][1].append(np.polyval(c, u["x"][key]))
            cv = {k: (np.mean(a), np.mean(b)) for k, (a, b) in cv.items()}
            agree = tot = 0; err = []
            for thr in (22, 24, 25, 26, 27):
                for f in sorted({k[0] for k in cv}):
                    ns = sorted(n for (g, n) in cv if g == f)
                    t = next((n for n in ns if cv[(f, n)][0] >= thr), None); p = next((n for n in ns if cv[(f, n)][1] >= thr), None)
                    tot += 1; agree += t == p
            res[f"{key} {name}"] = dict(agree=f"{agree}/{tot}", mae=float(np.mean([abs(a - b) for a, b in cv.values()])))
    return res


def placement(U):
    """Paired per-state differences: annealed/greedy layouts minus the rule layout of the same N."""
    rows = []
    for exp, rule, opts in (("results_exp2.jsonl", "ring", ("sa", "sad")), ("results_exp3.jsonl", "ring180", ("sa",)),
                            ("results.jsonl", "ring", ("greedy",))):
        d = defaultdict(dict)
        for u in U:
            if u["exp"] == exp:
                d[(u["layout"].rsplit("_", 1)[0], u["n"])][u["frame"]] = u["y"]
        for (fam, n), v in sorted(d.items()):
            if fam in opts and (rule, n) in d:
                f = [k for k in v if k in d[(rule, n)]]
                x = np.array([v[k] - d[(rule, n)][k] for k in f])
                bs = [rng.choice(x, len(x)).mean() for _ in range(2000)]
                rows.append(dict(exp=exp, layout=fam, rule=rule, n=n, diff=float(x.mean()), ci=np.percentile(bs, [2.5, 97.5]).round(2).tolist(), states=len(x)))
    return rows


if __name__ == "__main__":
    U = units()
    print(f"{len(U)} units (seeds averaged), from", {e: sum(u['exp'] == e for u in U) for e in EXPS})
    keys = ["n", "rule(-maxgap)", "coverage2", "neg_angle", "proxy_no_multi", "proxy"]
    out = {"indicators": [], "minN": minN(U), "placement": placement(U)}
    for k in keys:
        rho = spearmanr([u["x"][k] for u in U], [u["y"] for u in U])[0]
        a, t = pair_acc(U, k); lo, hi = boot(U, k)
        per = {e.split(".")[0]: round(pair_acc([u for u in U if u["exp"] == e], k)[0], 3) for e in EXPS}
        out["indicators"].append(dict(indicator=k, spearman=round(float(rho), 3), same_n_acc=round(a, 3), ci95=[round(lo, 3), round(hi, 3)], pairs=t, per_exp=per))
        print(f"{k:16s} spearman {rho:.3f} | same-N pair acc {a:.3f} [{lo:.3f}, {hi:.3f}] ({t} pairs) {per}")
    for k, v in out["minN"].items():
        print("min N", k, v)
    for r in out["placement"]:
        print("placement", r)
    json.dump(out, open("reanalysis.json", "w"), indent=1)
