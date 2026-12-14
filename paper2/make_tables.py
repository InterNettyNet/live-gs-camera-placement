# Reads the experiment outputs (json / jsonl in the repository root) and writes every number and table the paper
# uses into gen/: gen/numbers.tex (\N{name} macros) and gen/tab_*_{en,ja}.tex. Nothing in the paper is typed by hand.
# Run from this folder: python -I make_tables.py
import json, os
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT, GEN = os.path.dirname(HERE), os.path.join(HERE, "gen")
os.makedirs(GEN, exist_ok=True)
rd = lambda f: [json.loads(l) for l in open(os.path.join(ROOT, f))]
jl = lambda f: json.load(open(os.path.join(ROOT, f)))
NUM = {}

JA = {  # English -> Japanese table labels
    "Indicator": "指標", "Spearman": "Spearman", "Same-$N$ acc.": "同台数正答率", "95\\% CI": "95\\%区間",
    "Camera count only": "台数のみ", "Rule: even spacing (max.\\ gap)": "ルール：均等配置（最大間隔）",
    "Coverage ($\\geq$2 cameras)": "被覆率（2台以上）", "Angle gap only": "角度差のみ",
    "$Q$ without $\\geq$2 term": "$Q$（2台条件なし）", "$Q$": "$Q$",
    "Layout": "配置", "Ring 2.5 m": "リング 2.5 m", "Ring 4 m": "リング 4 m", "Ring 6 m": "リング 6 m",
    "Random": "ランダム", "$Q$-annealed": "$Q$ で最適化", "$Q_\\mathrm{res}$-annealed": "$Q_\\mathrm{res}$ で最適化",
    "Uniform motion": "一様な動き", "Biased motion": "偏った動き",
    "Chest-height ring": "胸の高さのリング", "Rotated ring": "回したリング",
    "Direction spread": "視線方向の分散", "Random (2)": "ランダム（2種）",
    "Setting": "条件", "Comparison": "比較", "Diff. [dB]": "差 [dB]", "Wins": "勝ち",
    "Full ring, 360\\textdegree": "全周，固定リング", "Stage, 180\\textdegree": "舞台，固定リング",
    "Wide rig, uniform": "広い候補，一様", "Wide rig, biased": "広い候補，偏り", "Panoptic (real)": "Panoptic（実）",
    "$Q$-annealed, sparse viewers": "$Q$ 最適化（疎な視点）", "$Q$-annealed, dense viewers": "$Q$ 最適化（密な視点）",
    "vs.\\ ring": "対 リング", "vs.\\ front ring": "対 前方リング", "vs.\\ ring 4 m": "対 リング 4 m",
    "vs.\\ ring 6 m": "対 リング 6 m", "vs.\\ chest ring": "対 胸の高さのリング", "vs.\\ rotated ring": "対 回したリング",
    "vs.\\ spread": "対 均等分散", "vs.\\ best rule (post hoc)": "対 最良ルール（事後選択）",
    "Full ring": "全周リング", "Front ring (rule)": "前方リング（規則）",
}


def put(name, value, fmt="{:.2f}"):
    NUM[name] = value if isinstance(value, str) else fmt.format(value)


def pm(d, digits=2):
    """'mean $\\pm$ SE' of paired differences (SE over states)."""
    d = np.asarray(d, float)
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
    return f"${d.mean():+.{digits}f} \\pm {se:.{digits}f}$"


def family(layout):
    return layout.rsplit("_", 1)[0]


def collect(rows, views=slice(None)):
    """{(family, n): {frame: [per-view psnr_fg, seed-averaged]}}"""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        acc[(family(r["layout"]), r["n"])][r["frame"]].append(np.array(r["psnr_fg"])[views])
    return {k: {f: np.mean(v, 0) for f, v in fr.items()} for k, fr in acc.items()}


def stats(c, fam, n):
    v = c[(fam, n)]
    return np.mean([x.mean() for x in v.values()]), np.percentile(np.concatenate(list(v.values())), 10)


def diffs(c, a, b, ns):
    return [c[(a, n)][f].mean() - c[(b, n)][f].mean() for n in ns for f in c[(a, n)] if f in c[(b, n)]]


def wins(d):
    return f"{int(np.sum(np.asarray(d) > 0))}/{len(d)}"


def ja(s):
    """Whole-cell translation, or translation of {...} arguments inside a cell (e.g. \\multicolumn headers)."""
    if s in JA:
        return JA[s]
    for k, v in JA.items():
        s = s.replace("{" + k + "}", "{" + v + "}")
    return s


def table(name, colspec, header, rows, size="\\footnotesize"):
    """Writes gen/tab_<name>_{en,ja}.tex (tabular only; caption lives in main_*.tex)."""
    for lang in ("en", "ja"):
        tr = ja if lang == "ja" else (lambda s: s)
        out = [size, f"\\begin{{tabular}}{{{colspec}}}", "\\toprule"]
        for h in header:
            out.append(" & ".join(tr(x) for x in h) + " \\\\")
        out.append("\\midrule")
        for r in rows:
            out.append("\\midrule" if r == "MID" else " & ".join(tr(x) if isinstance(x, str) else x for x in r) + " \\\\")
        out += ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(GEN, f"tab_{name}_{lang}.tex"), "w", encoding="utf-8").write("\n".join(out) + "\n")


# ---------------- 1. ranking (reanalysis.json, from reanalysis.py) ----------------
ra, old = jl("reanalysis.json"), {r["indicator"]: r for r in jl("proxy_ablation.json")}
lab = {"n": "Camera count only", "rule(-maxgap)": "Rule: even spacing (max.\\ gap)", "coverage2": "Coverage ($\\geq$2 cameras)",
       "neg_angle": "Angle gap only", "proxy_no_multi": "$Q$ without $\\geq$2 term", "proxy": "$Q$"}
key = {"n": "N", "rule(-maxgap)": "Rule", "coverage2": "Cov", "neg_angle": "Ang", "proxy_no_multi": "Qnm", "proxy": "Q"}
rows = []
for r in ra["indicators"]:
    k = key[r["indicator"]]
    put(f"acc{k}", r["same_n_acc"]); put(f"rho{k}", r["spearman"], "{:.3f}")
    put(f"ci{k}", f"[{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]")
    rows.append([lab[r["indicator"]], f"{r['spearman']:.3f}", f"{r['same_n_acc']:.2f}", f"[{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]"])
put("pairs", str(ra["indicators"][0]["pairs"]))
put("accQexpTwo", ra["indicators"][-1]["per_exp"]["results_exp2"])
table("rank", "lccc", [["Indicator", "Spearman", "Same-$N$ acc.", "95\\% CI"]], rows)
put("oldAcc", old["proxy(sigma=20)"]["pair_acc_same_n"]); put("oldPairs", str(old["proxy(sigma=20)"]["pairs"]))
for k, v in ra["minN"].items():
    put({"proxy sym->stage": "minNQa", "proxy stage->sym": "minNQb", "n sym->stage": "minNNa", "n stage->sym": "minNNb"}[k], v["agree"])

units = {(f, r["frame"], r["layout"]) for f in ("results.jsonl", "results_exp2.jsonl", "results_exp3.jsonl") for r in rd(f)}
put("units", str(len(units)))
put("runsOld", str(sum(len(rd(f)) for f in ("results.jsonl", "results_exp2.jsonl", "results_exp3.jsonl"))))

# seed noise (experiment 2: 3 seeds per layout and state)
g = defaultdict(list)
for r in rd("results_exp2.jsonl"):
    g[(r["frame"], r["layout"])].append(np.mean(r["psnr_fg"][15:30]))
put("seedSD", float(np.mean([np.std(v, ddof=1) for v in g.values() if len(v) > 1])))

# ---------------- 2. fixed ring: full 360 (exp2) and stage (exp3) ----------------
c2 = collect(rd("results_exp2.jsonl"), slice(15, 30))
d_sa, d_sad = diffs(c2, "sa", "ring", [8]), diffs(c2, "sad", "ring", [8])
put("expTwoSA", pm(d_sa)); put("expTwoSAD", pm(d_sad))
c3 = collect(rd("results_exp3.jsonl"))
rows = []
for fam, name in (("ring360", "Full ring"), ("ring180", "Front ring (rule)"), ("sa", "$Q$-annealed")):
    rows.append([name] + [f"{stats(c3, fam, n)[0]:.2f}\\,/\\,{stats(c3, fam, n)[1]:.1f}" for n in (4, 6, 8, 12)])
table("stage", "lcccc", [["Layout", "$N=4$", "$N=6$", "$N=8$", "$N=12$"]], rows)
for n in (4, 6, 8, 12):
    d = diffs(c3, "sa", "ring180", [n]); put(f"stage{n}", pm(d)); put(f"stageW{n}", wins(d))
d_stage = diffs(c3, "sa", "ring180", [4, 6, 8, 12])

# ---------------- 3. wide rig (exp4) ----------------
an = jl("analysis_v2.json")
lab4 = [("ring_r0", "Ring 2.5 m"), ("ring_r1", "Ring 4 m"), ("ring_r2", "Ring 6 m"), ("random1", "Random"),
        ("saq", "$Q$-annealed"), ("saqr", "$Q_\\mathrm{res}$-annealed")]
c4 = {D: collect(rd(f"results_exp4_{D}.jsonl")) for D in ("data6", "data7")}
rows = []
for fam, name in lab4:
    rows.append([name] + [f"{stats(c4[D], fam, n)[0]:.2f}\\,/\\,{stats(c4[D], fam, n)[1]:.1f}" for D in ("data6", "data7") for n in (4, 6, 8)])
table("wide", "l" + "c" * 6, [["", "\\multicolumn{3}{c}{Uniform motion}", "\\multicolumn{3}{c}{Biased motion}\\\\ \\cmidrule(lr){2-4}\\cmidrule(lr){5-7}%"],
                               ["Layout", "$N=4$", "$N=6$", "$N=8$", "$N=4$", "$N=6$", "$N=8$"]], rows)
put("nearGapLo", float(min(np.mean([c4[D][("ring_r1", n)][f].mean() - c4[D][("ring_r0", n)][f].mean() for f in c4[D][("ring_r1", n)]]) for D in c4 for n in (4, 6, 8))))
put("nearGapHi", float(max(np.mean([c4[D][("ring_r1", n)][f].mean() - c4[D][("ring_r0", n)][f].mean() for f in c4[D][("ring_r1", n)]]) for D in c4 for n in (4, 6, 8))))
put("pickQres", f"{sum(v['Q_res'] == 'ring_r1' for v in an['exp4'].values())}/{len(an['exp4'])}")
put("pickQfar", f"{sum(v['Q'] == 'ring_r2' for v in an['exp4'].values())}/{len(an['exp4'])}")
wide_diff = {}
for D, tag in (("data6", "U"), ("data7", "B")):
    for a, b, nm in (("saq", "ring_r1", "QvsFour"), ("saqr", "ring_r1", "QresvsFour"), ("saqr", "ring_r2", "QresvsSix"), ("saqr", "ring_r0", "QresvsNear")):
        d = diffs(c4[D], a, b, [4, 6, 8]); put(f"{nm}{tag}", pm(d)); put(f"{nm}{tag}W", wins(d)); wide_diff[(D, a, b)] = d
    rr = rd(f"results_exp4_{D}.jsonl"); gg = defaultdict(list)
    for r in rr:
        gg[(r["frame"], r["n"])].append((np.mean(r["proxy"]), np.mean(r["proxy_res"]), np.mean(r["psnr_fg"])))
    for i, nm in ((0, "accWQ"), (1, "accWQres")):
        ok = tot = 0
        for v in gg.values():
            for x in range(len(v)):
                for y in range(x + 1, len(v)):
                    if abs(v[x][2] - v[y][2]) < 0.2:
                        continue
                    s = (v[x][i] - v[y][i]) * (v[x][2] - v[y][2]); tot += 1; ok += 1 if s > 0 else 0.5 if s == 0 else 0
        put(f"{nm}{tag}", ok / tot)
put("runsWide", str(sum(len(rd(f"results_exp4_{D}.jsonl")) for D in c4)))

# ---------------- 4. Panoptic (exp5) ----------------
r5 = rd("results_exp5.jsonl"); c5 = collect(r5)
lab5 = [("ring", "Chest-height ring"), ("ringb", "Rotated ring"), ("spread", "Direction spread"),
        ("random", "Random (2)"), ("sa", "$Q$-annealed")]
for n in (4, 6, 8, 12):  # the two random layouts form one family in the table
    c5[("random", n)] = {f: (c5[("random1", n)][f] + c5[("random2", n)][f]) / 2 for f in c5[("random1", n)]}
rows = [[name] + [f"{stats(c5, fam, n)[0]:.2f}\\,/\\,{stats(c5, fam, n)[1]:.1f}" for n in (4, 6, 8, 12)] for fam, name in lab5]
table("pano", "lcccc", [["Layout", "$N=4$", "$N=6$", "$N=8$", "$N=12$"]], rows)
NS5 = (4, 6, 8, 12)
for b, nm in (("ring", "PvsRing"), ("ringb", "PvsRingb"), ("spread", "PvsSpread")):
    d = diffs(c5, "sa", b, NS5); put(nm, pm(d)); put(nm + "W", wins(d))
best = [c5[("sa", n)][f].mean() - max(c5[(b, n)][f].mean() for b in ("ring", "ringb", "spread")) for n in NS5 for f in c5[("sa", n)]]
put("PvsBest", pm(best)); put("PvsBestW", wins(best))
rot = [abs(np.mean([c5[("ring", n)][f].mean() for f in c5[("ring", n)]]) - np.mean([c5[("ringb", n)][f].mean() for f in c5[("ringb", n)]])) for n in NS5]
put("rotMax", float(max(rot))); put("rotMaxN", str(NS5[int(np.argmax(rot))]))
mean_by = lambda fam, n: np.mean([c5[(fam, n)][f].mean() for f in c5[(fam, n)]])
put("pickPano", f"{sum(mean_by(v['Q'], int(n)) == max(mean_by(b, int(n)) for b in ('ring', 'ringb', 'spread')) for n, v in an['exp5'].items())}/{len(an['exp5'])}")
gg = defaultdict(list)
for r in r5:
    gg[(r["frame"], r["n"])].append((np.mean(r["proxy"]), np.mean(r["psnr_fg"])))
ok = tot = 0
for v in gg.values():
    for x in range(len(v)):
        for y in range(x + 1, len(v)):
            if abs(v[x][1] - v[y][1]) < 0.2:
                continue
            s = (v[x][0] - v[y][0]) * (v[x][1] - v[y][1]); tot += 1; ok += 1 if s > 0 else 0.5 if s == 0 else 0
put("accPano", ok / tot); put("pairsPano", str(tot)); put("runsPano", str(len(r5)))
put("runsTotal", str(sum(int(NUM[k]) for k in ("runsOld", "runsWide", "runsPano")) + len(rd("results_real.jsonl"))))

# ---------------- 5. Neural 3D Video (front-facing, earlier pilot) ----------------
rr = rd("results_real.jsonl"); g = defaultdict(list)
for r in rr:
    g[(family(r["layout"]), r["n"])].append(np.mean(r["psnr_fg"]))
for n in (6, 8):
    put(f"nvSpread{n}", float(np.mean(g[("spread", n)]))); put(f"nvSA{n}", float(np.mean(g[("sa", n)])))

# ---------------- key paired differences ----------------
rows = [["Full ring, 360\\textdegree", "$Q$-annealed, sparse viewers", "vs.\\ ring", NUM["expTwoSA"], wins(d_sa)],
        ["", "$Q$-annealed, dense viewers", "vs.\\ ring", NUM["expTwoSAD"], wins(d_sad)],
        ["Stage, 180\\textdegree", "$Q$-annealed", "vs.\\ front ring", pm(d_stage), wins(d_stage)], "MID"]
for D, nm in (("data6", "Wide rig, uniform"), ("data7", "Wide rig, biased")):
    rows += [[nm, "$Q$-annealed", "vs.\\ ring 4 m", pm(wide_diff[(D, "saq", "ring_r1")]), wins(wide_diff[(D, "saq", "ring_r1")])],
             ["", "$Q_\\mathrm{res}$-annealed", "vs.\\ ring 4 m", pm(wide_diff[(D, "saqr", "ring_r1")]), wins(wide_diff[(D, "saqr", "ring_r1")])],
             ["", "$Q_\\mathrm{res}$-annealed", "vs.\\ ring 6 m", pm(wide_diff[(D, "saqr", "ring_r2")]), wins(wide_diff[(D, "saqr", "ring_r2")])]]
rows += ["MID", ["Panoptic (real)", "$Q$-annealed", "vs.\\ chest ring", NUM["PvsRing"], NUM["PvsRingW"]],
         ["", "$Q$-annealed", "vs.\\ rotated ring", NUM["PvsRingb"], NUM["PvsRingbW"]],
         ["", "$Q$-annealed", "vs.\\ spread", NUM["PvsSpread"], NUM["PvsSpreadW"]],
         ["", "$Q$-annealed", "vs.\\ best rule (post hoc)", NUM["PvsBest"], NUM["PvsBestW"]]]
table("diff", "lllcc", [["Setting", "Layout", "Comparison", "Diff. [dB]", "Wins"]], rows)

with open(os.path.join(GEN, "numbers.tex"), "w", encoding="utf-8") as f:
    f.write("% generated by make_tables.py -- do not edit\n")
    for k, v in sorted(NUM.items()):
        f.write(f"\\expandafter\\def\\csname pn@{k}\\endcsname{{{v}}}\n")
print(len(NUM), "numbers;", sorted(os.listdir(GEN)))
