# Figures and summary tables for the paper (reads results*.jsonl / layouts*.json; writes paper/figs/*.png, paper/tables.json).
import json, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, wilcoxon

plt.rcParams.update({"font.family": ["Yu Gothic", "MS Gothic"], "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight"})
os.makedirs("paper/figs", exist_ok=True)
GREY, LIGHT, BLUE, DARK = "#8c8c8c", "#c8c8c8", "#1f6fd1", "#333333"
rd = lambda f: [json.loads(l) for l in open(f)] if os.path.exists(f) else []
T = {}  # numbers quoted in the paper


def azel(S):  # rig index -> (azimuth deg, height m)
    return [(c % 24) * 15 for c in S], [(1.0, 2.2)[c // 24] for c in S]


def topview(ax, S, title, front_only=False):
    th = np.linspace(0, 2 * np.pi, 200)
    a0, a1 = (-np.pi / 2, np.pi / 2) if front_only else (0, 2 * np.pi)
    t = np.linspace(a0, a1, 100)
    ax.fill(np.r_[3 * np.cos(t), 4.5 * np.cos(t[::-1])], np.r_[3 * np.sin(t), 4.5 * np.sin(t[::-1])], color="#e7f1fb", lw=0)
    ax.plot(1.3 * np.cos(th), 1.3 * np.sin(th), color=GREY, lw=0.8, ls="--")
    a = np.radians(np.arange(24) * 15)
    ax.scatter(4 * np.cos(a), 4 * np.sin(a), s=6, color=LIGHT, zorder=2)
    az, h = azel(S)
    ar = np.radians(az)
    ax.scatter(4 * np.cos(ar), 4 * np.sin(ar), s=[28 if x > 2 else 18 for x in h], c=[BLUE if x > 2 else DARK for x in h], zorder=3)
    ax.set_aspect("equal"); ax.set_xlim(-5, 5); ax.set_ylim(-5, 5); ax.axis("off"); ax.set_title(title, fontsize=8)


# ---------- Fig 1: setup (symmetric and stage), example layouts ----------
L2, Ld, L3 = json.load(open("layouts_sa.json")), json.load(open("layouts_sad.json")), json.load(open("layouts_exp3.json"))
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.0))
topview(axs[0], L2["ring_8"], "全周型\n等間隔リング（8台）")
topview(axs[1], L2["sa_8"], "全周型\n15視点で最適化（8台）")
topview(axs[2], Ld["sad_8"], "全周型\n密な48視点で最適化（8台）")
topview(axs[3], L3["sa_8"], "舞台型（客席は右半分）\n指標で最適化（8台）", front_only=True)
fig.text(0.5, -0.04, "水色：視聴範囲　破線：被写体の移動範囲　灰点：候補位置（24方位×2高さ）　黒：低い段(1.0 m)　青：高い段(2.2 m)", ha="center", fontsize=7)
fig.savefig("paper/figs/fig1_layouts.png"); plt.close(fig)
gap = lambda S: float(np.max(np.diff(np.r_[np.sort(azel(S)[0]), np.sort(azel(S)[0])[0] + 360])))
T["gap"] = {k: gap(v) for k, v in {**L2, **Ld}.items()}

# ---------- Fig 2: Exp1 quality vs N on held-out viewers ----------
E = slice(15, 30)
R1 = rd("results.jsonl") + rd("results_heldout.jsonl")
fam = lambda r: r["layout"].split("_")[0].rstrip("12")
by = defaultdict(list)
for r in R1:
    by[(fam(r), r["n"])] += r["psnr_fg"][E]
ns = [4, 6, 8, 12, 16, 24]
fig, ax = plt.subplots(figsize=(3.4, 2.4))
sty = {"ring": (DARK, "-", "等間隔リング"), "random": (LIGHT, "-", "ランダム"),
       "greedy": (GREY, "--", "貪欲法（評価データで最適化・参考）"), "greedyHO": (BLUE, "-", "貪欲法（評価データを除いて最適化）")}
T["exp1"] = {}
for k, (c, ls, lab) in sty.items():
    y = [np.mean(by[(k, n)]) for n in ns]
    T["exp1"][k] = [round(v, 2) for v in y]
    ax.plot(ns, y, color=c, ls=ls, marker="o", ms=3, lw=1.6 if k == "greedyHO" else 1.2, label=lab)
ax.set_xlabel("カメラ台数 N"); ax.set_ylabel("被写体PSNR [dB]"); ax.set_xticks(ns); ax.legend(fontsize=6.5, frameon=False)
fig.savefig("paper/figs/fig2_exp1.png"); plt.close(fig)

# ---------- Fig 3: Exp2 SA(sparse/dense) minus ring ----------
R2 = rd("results_exp2.jsonl")
v2 = defaultdict(list)
for r in R2:
    v2[(r["layout"], r["frame"])].append(np.mean(r["psnr_fg"][E]))
frames2 = sorted({r["frame"] for r in R2})
T["exp2"] = {"seed_std": float(np.mean([np.std(x, ddof=1) for x in v2.values() if len(x) > 1]))}
fig, ax = plt.subplots(figsize=(3.4, 2.2))
for j, (k, c, lab) in enumerate((("sa", LIGHT, "15視点で最適化"), ("sad", BLUE, "密な48視点で最適化"))):
    for i, n in enumerate([6, 8, 12]):
        d = [np.mean(v2[(f"{k}_{n}", f)]) - np.mean(v2[(f"ring_{n}", f)]) for f in frames2]
        m, se = np.mean(d), np.std(d, ddof=1) / np.sqrt(len(d))
        T["exp2"][f"{k}_{n}"] = dict(diff=round(m, 2), se=round(se, 2), wins=int(sum(x > 0 for x in d)), states=len(d),
                                    p=round(float(wilcoxon(d).pvalue), 3))
        ax.bar(i + (j - 0.5) * 0.36, m, 0.34, yerr=se, color=c, capsize=2, label=lab if i == 0 else None)
ax.axhline(0, color=DARK, lw=0.8); ax.set_xticks(range(3)); ax.set_xticklabels(["6台", "8台", "12台"])
ax.set_ylabel("リングとの差 [dB]"); ax.legend(fontsize=7, frameon=False)
fig.savefig("paper/figs/fig3_exp2.png"); plt.close(fig)

# ---------- Fig 4: Exp3 stage ----------
R3 = rd("results_exp3.jsonl")
st3, all3 = defaultdict(dict), defaultdict(list)
for r in R3:
    k = r["layout"].split("_")[0]
    st3[(k, r["n"])][r["frame"]] = np.mean(r["psnr_fg"]); all3[(k, r["n"])] += r["psnr_fg"]
ns3 = [4, 6, 8, 12]
fig, ax = plt.subplots(figsize=(3.4, 2.4))
T["exp3"] = {}
for k, c, lab in (("ring360", LIGHT, "全周リング"), ("ring180", DARK, "前方180$^{\circ}$リング（手設計）"), ("sa", BLUE, "提案：指標で最適化")):
    y = [np.mean(all3[(k, n)]) for n in ns3]
    T["exp3"][k] = [round(v, 2) for v in y]
    T["exp3"][k + "_p10"] = [round(float(np.quantile(all3[(k, n)], .1)), 2) for n in ns3]
    ax.plot(ns3, y, color=c, marker="o", ms=3, lw=1.6 if k == "sa" else 1.2, label=lab)
ax.axhline(26, color=GREY, lw=0.6, ls=":"); ax.text(3.9, 26.12, "26 dB", fontsize=7, color=GREY, va="bottom")
ax.set_xlabel("カメラ台数 N"); ax.set_ylabel("被写体PSNR [dB]"); ax.set_xticks(ns3); ax.legend(fontsize=7, frameon=False)
fig.savefig("paper/figs/fig4_exp3.png"); plt.close(fig)
for n in ns3:
    for b in ("ring180", "ring360"):
        d = [st3[("sa", n)][f] - st3[(b, n)][f] for f in st3[("sa", n)]]
        T["exp3"][f"sa-{b}_{n}"] = dict(diff=round(np.mean(d), 2), se=round(np.std(d, ddof=1) / np.sqrt(len(d)), 2),
                                        wins=int(sum(x > 0 for x in d)), states=len(d), p=round(float(wilcoxon(d).pvalue), 3))

# ---------- Fig 5: proxy vs quality (all synthetic runs) + indicator comparison ----------
from proxy_ablation import load_runs
runs = [r for r in load_runs() if "proxy" in r]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.62})
cols = {"results.jsonl": GREY, "results_heldout.jsonl": GREY, "results_exp2.jsonl": DARK, "results_exp3.jsonl": BLUE}
labs = {"results.jsonl": "実験1", "results_exp2.jsonl": "実験2", "results_exp3.jsonl": "実験3（舞台型）"}
for ex, c in cols.items():
    rr = [r for r in runs if r["exp"] == ex]
    axs[0].scatter([np.mean(np.array(r["proxy"])[r["E"]]) for r in rr], [r["y"] for r in rr], s=5, color=c, alpha=0.7, label=labs.get(ex))
x = [np.mean(np.array(r["proxy"])[r["E"]]) for r in runs]; y = [r["y"] for r in runs]
T["proxy_spearman_all"] = round(float(spearmanr(x, y)[0]), 3); T["n_runs_synth"] = len(runs)
axs[0].set_xlabel("予測指標 Q（学習不要）"); axs[0].set_ylabel("被写体PSNR [dB]"); axs[0].legend(fontsize=7, frameon=False)
abl = json.load(open("proxy_ablation.json"))  # Spearman over all 363 runs (sigma sensitivity)
# Same-N pair accuracy: seed-averaged (experiment, state, layout) units from reanalysis.py. The run-level pairs in
# proxy_ablation.json also pair identical camera sets (e.g. the same layout with another seed), so are not used here.
REA = json.load(open("reanalysis.json"))["indicators"]
names = {"n": "台数のみ", "rule(-maxgap)": "均等配置の規則", "coverage2": "被覆（2台以上）", "neg_angle": "平均角度差",
         "proxy_no_multi": "Q（2台条件なし）", "proxy": "Q（提案, σ=20$^{\circ}$）"}
sel = [a for a in REA if a["indicator"] in names]
acc = np.array([a["same_n_acc"] for a in sel]); ci = np.array([a["ci95"] for a in sel])
axs[1].barh([names[a["indicator"]] for a in sel], acc, xerr=[acc - ci[:, 0], ci[:, 1] - acc], capsize=2,
            color=[BLUE if a["indicator"] == "proxy" else LIGHT for a in sel])
axs[1].axvline(0.5, color=GREY, lw=0.6, ls=":"); axs[1].set_xlim(0.4, 1.0)
axs[1].set_xlabel("同じ台数での配置の順位の正答率（212組）"); axs[1].invert_yaxis()
fig.savefig("paper/figs/fig5_proxy.png"); plt.close(fig)
T["ablation"] = abl
T["same_n_seed_avg"] = REA

# ---------- Fig 6: real data ----------
RR = rd("results_real.jsonl")
if RR:
    fr = defaultdict(list)
    for r in RR:
        fr[(r["layout"].split("_")[0].rstrip("123"), r["n"])].append(r)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={"wspace": 0.32})
    T["real"] = {}
    for k, c, lab in (("cluster", LIGHT, "密集（中央に固める）"), ("random", GREY, "ランダム（3通り平均）"),
                      ("spread", DARK, "等間隔"), ("sa", BLUE, "提案：指標で最適化")):
        nn = sorted(n for (g, n) in fr if g == k)
        if not nn:
            continue
        for ax, met in zip(axs, ("psnr", "lpips")):
            yv = [np.mean([np.mean(r[met]) for r in fr[(k, n)]]) for n in nn]
            T["real"][f"{k}_{met}"] = dict(zip(nn, [round(v, 3) for v in yv]))
            ax.plot(nn, yv, color=c, marker="o", ms=3, lw=1.6 if k == "sa" else 1.2, label=lab)
    if ("all", 16) in fr:
        for ax, met in zip(axs, ("psnr", "lpips")):
            ax.axhline(np.mean(fr[("all", 16)][0][met]), color=GREY, lw=0.6, ls=":")
        T["real"]["all16"] = {m: round(float(np.mean(fr[("all", 16)][0][m])), 3) for m in ("psnr", "lpips", "ssim")}
    axs[0].set_ylabel("PSNR [dB]"); axs[1].set_ylabel("LPIPS（低いほど良い）")
    for ax in axs:
        ax.set_xlabel("カメラ台数 N"); ax.set_xticks([4, 6, 8, 12])
    axs[0].legend(fontsize=6.5, frameon=False)
    fig.savefig("paper/figs/fig6_real.png"); plt.close(fig)
    rp = [r for r in RR if "proxy" in r]
    if len(rp) > 3:
        T["real"]["proxy_spearman"] = round(float(spearmanr([np.mean(r["proxy"]) for r in rp], [np.mean(r["psnr"]) for r in rp])[0]), 3)
        g = defaultdict(list)
        for r in rp:
            g[r["n"]].append((np.mean(r["proxy"]), np.mean(r["psnr"])))
        T["real"]["proxy_within_n"] = {n: round(float(spearmanr(*zip(*v))[0]), 3) for n, v in g.items() if len(v) >= 3}

# ---------- re-verification table ----------
RV = rd("results_reverify.jsonl")
if RV:
    t = defaultdict(list)
    for r in RV:
        t[(r["layout"], r["iters"])].append((np.mean(r["psnr_fg"]), np.mean(r["psnr"]), np.mean(r["ssim"]), np.mean(r["lpips"])))
    T["reverify"] = {f"{k}@{it}": [round(float(x), 4) for x in np.mean(v, 0)] + [len(v)] for (k, it), v in sorted(t.items())}

# ---------- Fig 7: planner, predicted vs measured on fresh states (eval_planner_val.py) ----------
if os.path.exists("planner_val_summary.json"):
    PVS = json.load(open("planner_val_summary.json"))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"wspace": 0.32})
    for ax, case, title in zip(axs, ("stage", "arena"), ("舞台型（客席180$^{\circ}$）", "全周型")):
        rows = [r for r in PVS["rows"] if r["case"] == case]
        for lay, c, lab in (("ring360", GREY, "全周リング"), ("arc_ring", DARK, "客席側に等間隔"), ("optimized", BLUE, "指標で最適化")):
            rr = sorted([r for r in rows if r["layout"] == lay], key=lambda r: r["n"])
            if not rr:
                continue
            ax.errorbar([r["n"] for r in rr], [r["meas"] for r in rr], yerr=[r["state_sd"] / np.sqrt(r["n_states"]) for r in rr],
                        color=c, marker="o", ms=3, lw=1.2, capsize=2, label=lab + "（実測）")
            ax.plot([r["n"] for r in rr], [r["pred_new"] for r in rr], color=c, ls="--", lw=0.9, label=lab + "（予測）")
        ax.axhline(26, color=GREY, lw=0.6, ls=":")
        ax.set_title(title, fontsize=8); ax.set_xlabel("カメラ台数 N"); ax.set_ylabel("被写体PSNR [dB]")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.07))
    fig.savefig("paper/figs/fig7_planner.png"); plt.close(fig)
    T["planner_val"] = {k: PVS[k] for k in PVS if k != "rows"}

# ---------- Fig 8 (paper fig. 5): straight-line rig (exp6), same states and viewers as exp3 ----------
R6 = rd("results_exp6.jsonl")
if R6 and os.path.exists("layouts_exp6.json"):
    L6 = json.load(open("layouts_exp6.json"))
    if os.path.exists("data8/f8/meta.npz"):  # data8/ (rendered scene) is not in the repo: keep the 30 test-view azimuths in exp6_views.json
        vp = np.load("data8/f8/meta.npz", allow_pickle=False)["test_c2w"][:, :3, 3]
        json.dump({"azimuth_deg": [round(float(a), 2) for a in np.degrees(np.arctan2(vp[:, 1], vp[:, 0]))]}, open("exp6_views.json", "w"))
    CEN = np.abs(np.array(json.load(open("exp6_views.json"))["azimuth_deg"])) <= 45  # inside the line's span (15 of 30)
    all6 = defaultdict(list)
    for r in R6:
        all6[(r["layout"].rsplit("_", 1)[0], r["n"])].append(np.array(r["psnr_fg"]))
    arc3 = defaultdict(list)
    for r in R3:
        arc3[(r["layout"].split("_")[0], r["n"])].append(np.array(r["psnr_fg"]))
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.5), gridspec_kw={"width_ratios": [0.55, 0.55, 1.1, 1.1], "wspace": 0.55})
    for ax, key, title in ((axs[0], "even_8", "等間隔（8台）"), (axs[1], "sa_8", "Q で最適化（8台）")):
        t = np.linspace(-np.pi / 2, np.pi / 2, 100)
        ax.fill(np.r_[3 * np.cos(t), 4.5 * np.cos(t[::-1])], np.r_[3 * np.sin(t), 4.5 * np.sin(t[::-1])], color="#e7f1fb", lw=0)
        for sgn in (-1, 1):  # the line's own span, |azimuth| <= 45 deg
            ax.plot([0, 4.4], [0, sgn * 4.4], color=GREY, lw=0.5, ls=":")
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(1.3 * np.cos(th), 1.3 * np.sin(th), color=GREY, lw=0.8, ls="--")
        yy = -4 + 8 * np.arange(24) / 23
        ax.scatter(np.full(24, 4.0), yy, s=5, color=LIGHT, zorder=2)
        S = L6[key]
        ax.scatter([4.0] * len(S), [yy[c % 24] for c in S], s=[26 if c >= 24 else 16 for c in S],
                   c=[BLUE if c >= 24 else DARK for c in S], zorder=3)
        ax.set_aspect("equal"); ax.set_xlim(-1.6, 4.9); ax.set_ylim(-4.8, 4.8); ax.axis("off"); ax.set_title(title, fontsize=7.5)
    ns6 = [4, 6, 8, 12]
    T["exp6"] = {}
    m_ = lambda v, sub: float(np.mean([x[sub] for x in v]))
    for ax, sub, title in ((axs[2], slice(None), "全30視点"), (axs[3], CEN, "直線が見込む範囲内の15視点")):
        for k, c, ls, lab in (("mid", LIGHT, "-", "中央4 mに等間隔"), ("random", GREY, "-", "ランダム"),
                              ("even", DARK, "-", "等間隔"), ("sa", BLUE, "-", "Q の最悪側で最適化"),
                              ("saqc", BLUE, ":", "Q（±45$^{\circ}$の視点で最適化）")):
            if any((k, n) not in all6 for n in ns6) or (k == "saqc" and sub is not CEN):
                continue
            y = [m_(all6[(k, n)], sub) for n in ns6]
            ax.plot(ns6, y, color=c, ls=ls, marker="o", ms=2.5, lw=1.5 if k == "sa" else 1.1, label=lab)
        ax.plot(ns6, [m_(arc3[("ring180", n)], sub) for n in ns6], color=DARK, ls="--", lw=0.9, label="参考：前方の半円（実験3）")
        ax.axhline(26, color=GREY, lw=0.6, ls=":"); ax.set_title(title, fontsize=7.5)
        ax.set_xlabel("カメラ台数 N"); ax.set_xticks(ns6); ax.set_ylim(13, 30)
    axs[2].set_ylabel("被写体PSNR [dB]", fontsize=7, labelpad=1)
    h, l = axs[3].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.3, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.62, -0.02))
    for k in sorted({k for k, _ in all6}):
        T["exp6"][k] = [round(m_(all6[(k, n)], slice(None)), 2) for n in ns6]
        T["exp6"][k + "_centre"] = [round(m_(all6[(k, n)], CEN), 2) for n in ns6]
        T["exp6"][k + "_side"] = [round(m_(all6[(k, n)], ~CEN), 2) for n in ns6]
    fig.text(0.5, -0.23, "候補：x = 4 m の直線上（y = −4〜4 m）に24位置×2高さ．水色：客席　点線：直線が見込む範囲", ha="center", fontsize=6.5)
    fig.savefig("paper/figs/fig8_line.png"); plt.close(fig)
    if os.path.exists("exp6_summary.json"):
        T["exp6"]["summary"] = json.load(open("exp6_summary.json"))

# ---------- real 360-degree dome (CMU Panoptic, exp5): per-layout mean / p10 over 4 states x 7 viewers ----------
R5 = rd("results_exp5.jsonl")
if R5:
    p5, rnd = defaultdict(list), defaultdict(list)
    for r in R5:
        k = r["layout"].rsplit("_", 1)[0]
        if k.startswith("random"):  # the two random layouts are averaged per (state, viewer), as in paper2/make_tables.py
            rnd[(r["n"], r["frame"])].append(np.array(r["psnr_fg"]))
        else:
            p5[(k, r["n"])] += r["psnr_fg"]
    for (n, f), v in sorted(rnd.items()):
        p5[("random", n)] += list(np.mean(v, 0))
    T["pano"] = {f"{k}_{n}": [round(float(np.mean(v)), 2), round(float(np.quantile(v, .1)), 2)] for (k, n), v in sorted(p5.items())}
    T["pano"]["rho_Q"] = round(float(spearmanr([np.mean(r["proxy"]) for r in R5], [np.mean(r["psnr_fg"]) for r in R5])[0]), 3)
    T["pano"]["rho_N"] = round(float(spearmanr([r["n"] for r in R5], [np.mean(r["psnr_fg"]) for r in R5])[0]), 3)
    T["pano"]["runs"] = len(R5)

T["minN"] = json.load(open("predict_minN.json")) if os.path.exists("predict_minN.json") else None
json.dump(T, open("paper/tables.json", "w"), indent=1, ensure_ascii=False, default=float)
print(json.dumps({k: T[k] for k in T if k not in ("ablation", "gap")}, ensure_ascii=False, default=float)[:3000])
