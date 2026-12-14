# Summary of experiment 6 (straight-line rig) and its paired comparison with experiment 3 (front arc, same states and
# viewers). Writes exp6_summary.json. python analyze_exp6.py
import json
import numpy as np
from scipy.stats import wilcoxon

NS = [4, 6, 8, 12]
load = lambda p: [json.loads(l) for l in open(p)]
r6, r3 = load("results_exp6.jsonl"), load("results_exp3.jsonl")
st = lambda f: f.split("/")[-1]                       # data8/f9 and data3/f9 are the same state
tab = {}                                              # (rig, layout, n) -> {state: [30 per-view fg PSNR]}
for rig, rs in (("line", r6), ("arc", r3)):
    for r in rs:
        tab.setdefault((rig, r["layout"].rsplit("_", 1)[0], r["n"]), {})[st(r["frame"])] = np.array(r["psnr_fg"])


_p = np.load("data8/f8/meta.npz")["test_c2w"][:, :3, 3]               # identical for every state (and in data3)
CEN = np.abs(np.degrees(np.arctan2(_p[:, 1], _p[:, 0]))) <= 45          # viewers inside the line's own span
SUB = {"all": slice(None), "centre": CEN, "side": ~CEN}


def summ(k, sub="all"):
    v = np.concatenate([x[SUB[sub]] for x in tab[k].values()])
    return dict(mean=round(float(v.mean()), 2), p10=round(float(np.percentile(v, 10)), 2), states=len(tab[k]))


def paired(a, b, sub="all"):
    """a - b over common states: per-state mean difference, mean +- s.e., wins, Wilcoxon p."""
    s = sorted(set(tab[a]) & set(tab[b]))
    d = np.array([tab[a][x][SUB[sub]].mean() - tab[b][x][SUB[sub]].mean() for x in s])
    p = float(wilcoxon(d).pvalue) if len(d) > 1 and np.any(d) else 1.0
    return dict(diff=round(float(d.mean()), 2), se=round(float(d.std(ddof=1) / np.sqrt(len(d))), 2),
                wins=f"{int((d > 0).sum())}/{len(d)}", p=round(p, 3))


out = {"viewers": dict(centre=int(CEN.sum()), side=int((~CEN).sum())), "table": {}, "paired": {}, "minN26": {}}
for k in sorted(tab, key=lambda k: (k[0], k[1], k[2])):
    out["table"]["{}_{}_{}".format(*k)] = {sub: summ(k, sub) for sub in SUB}
for n in NS:
    for a, b in ((("line", "sa"), ("line", "even")), (("line", "mid"), ("line", "even")),
                 (("line", "random"), ("line", "even")), (("line", "even"), ("arc", "ring180")),
                 (("line", "sa"), ("arc", "sa")), (("line", "even"), ("arc", "ring360")),
                 (("line", "saqr"), ("line", "even")), (("line", "saqm"), ("line", "even")), (("line", "saqc"), ("line", "even"))):
        if (*a, n) in tab and (*b, n) in tab:
            out["paired"][f"{a[0]}_{a[1]}-{b[0]}_{b[1]}_{n}"] = {sub: paired((*a, n), (*b, n), sub) for sub in SUB}
for sub in ("all", "centre"):
    for rig, lay in (("line", "even"), ("line", "mid"), ("line", "sa"), ("line", "saqc"), ("line", "random"),
                     ("arc", "ring180"), ("arc", "sa"), ("arc", "ring360")):
        if all((rig, lay, n) in tab for n in NS):
            ok = [n for n in NS if summ((rig, lay, n), sub)["mean"] >= 26]
            out["minN26"][f"{rig}_{lay}_{sub}"] = min(ok) if ok else None

# Q on the line rig: same-N pairs of layouts within a state, |dPSNR| >= 0.2 dB (as in table 2)
pairs = hit = 0
by = {}
MAIN = ("even", "mid", "random", "sa")
r6m = [r for r in r6 if r["layout"].rsplit("_", 1)[0] in MAIN]
for r in r6m:
    by.setdefault((r["frame"], r["n"]), []).append((np.mean(r["psnr_fg"]), np.mean(r["proxy"])))
for v in by.values():
    for i in range(len(v)):
        for j in range(i + 1, len(v)):
            if abs(v[i][0] - v[j][0]) < 0.2:
                continue
            pairs += 1
            dq = v[i][1] - v[j][1]
            hit += 0.5 if dq == 0 else float((dq > 0) == (v[i][0] > v[j][0]))
out["Q_pairs"] = dict(pairs=pairs, acc=round(hit / max(pairs, 1), 3))
q = [np.mean(r["proxy"]) for r in r6m]; p = [np.mean(r["psnr_fg"]) for r in r6m]
from scipy.stats import spearmanr
out["Q_rho_line"] = round(float(spearmanr(q, p)[0]), 3)
out["N_rho_line"] = round(float(spearmanr([r["n"] for r in r6m], p)[0]), 3)
out["runs"] = len(r6); out["runs_main"] = len(r6m)
json.dump(out, open("exp6_summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
