# Experiment 6 (straight-line rig): the stage audience of experiment 3 (front 180 deg), but the 48 candidates lie on
# the straight line x = 4 m, y in [-4, 4] m (24 positions x 2 heights, aimed at the stage centre), as in a front-facing
# rig such as Neural 3D Video. data8 is rendered with the same "15 7" states and the same test viewers as data3, so
# every layout here pairs with the front-arc layouts of experiment 3 on identical states and viewers.
# Rules (scene-free): even spacing along the line, even spacing over the middle half only, random.
# Optimised: annealing on Q (26 front-arc viewer samples, 8 fit states), started from the better rule.
# Diagnostics: the same annealing on Q_res (proxy2, distance term), on the mean of Q instead of its CVaR, and on Q
# with the optimiser viewers limited to the line's own span (|azimuth| <= 45 deg; scored on the matching test viewers).
# python exp6.py [layouts-only]
import json, os, sys, time
import numpy as np
import proxy, proxy2, train

D = "data8"
FIT, EVAL = [f"{D}/f{i}" for i in range(8)], [f"{D}/f{i}" for i in range(8, 15)]
NS, OUT, LAY, NP = [4, 6, 8, 12], "results_exp6.jsonl", "layouts_exp6.json", proxy.N_AZ


def line_even(n):
    """n cameras evenly spaced along the line, heights alternating."""
    return sorted((i % 2) * NP + round(i * (NP - 1) / (n - 1)) for i in range(n))


def line_mid(n):
    """n cameras evenly spaced over the middle half of the line (y in [-2, 2] m), heights alternating."""
    return sorted((i % 2) * NP + round(6 + i * 11 / (n - 1)) for i in range(n))


if __name__ == "__main__":
    for n in NS:
        assert len(set(line_even(n))) == n and len(set(line_mid(n))) == n, n
    if os.path.exists(LAY):
        layouts = json.load(open(LAY))
    else:
        f = proxy2.Fast([dict(np.load(f"{s}/meta.npz")) for s in FIT], "opt")
        layouts = {}
        for n in NS:
            rules = {f"even_{n}": line_even(n), f"mid_{n}": line_mid(n)}
            layouts.update(rules)
            layouts[f"random_{n}"] = proxy.random_layout(n, n)
            t = time.time()
            s0 = max(rules.values(), key=f.cvar)
            S, J = proxy.anneal(f, s0, iters=2000)
            layouts[f"sa_{n}"] = S
            print(f"N={n} cvar even={f.cvar(rules[f'even_{n}']):.3f} mid={f.cvar(rules[f'mid_{n}']):.3f} "
                  f"sa={J:.3f} {S} ({time.time() - t:.0f}s)", flush=True)
        json.dump(layouts, open(LAY, "w"))
    if "saqr_4" not in layouts:  # diagnostics added after the first run: Q_res (distance term) and the mean of Q
        ms = [dict(np.load(f"{s}/meta.npz")) for s in FIT]
        fq, fr = proxy2.Fast(ms, "opt"), proxy2.Fast(ms, "opt", res=True)
        mean_q = type("MeanQ", (), {"cvar": staticmethod(fq.mean)})  # anneal() maximises .cvar
        for n in NS:
            rules = [line_even(n), line_mid(n)]
            for tag, f in (("saqr", fr), ("saqm", mean_q)):
                S, J = proxy.anneal(f, max(rules, key=f.cvar), iters=2000)
                layouts[f"{tag}_{n}"] = S
                print(f"N={n} {tag}: {J:.3f} {S}", flush=True)
        json.dump(layouts, open(LAY, "w"))
    if "saqc_4" not in layouts:  # audience restricted to the line's own span: optimiser viewers with |azimuth| <= 45 deg
        CEN = list(range(3, 10)) + list(range(16, 23))  # of the 26 front-arc slots (13 per height, azimuth -90..+90)
        ms = [dict(np.load(f"{s}/meta.npz")) for s in FIT]
        ms = [{**m, "opt_c2w": m["opt_c2w"][CEN], "vis_opt": m["vis_opt"][:, CEN]} for m in ms]
        fc = proxy2.Fast(ms, "opt")
        for n in NS:
            S, J = proxy.anneal(fc, max([line_even(n), line_mid(n)], key=fc.cvar), iters=2000)
            layouts[f"saqc_{n}"] = S
            print(f"N={n} saqc: {J:.3f} {S}", flush=True)
        json.dump(layouts, open(LAY, "w"))
    if len(sys.argv) > 1:
        sys.exit()

    done = {(r["frame"], r["layout"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    for fd in EVAL:
        m, data = dict(np.load(f"{fd}/meta.npz")), train.load(fd)
        fq = proxy2.Fast([m], "test", npts=0)
        for name, S in layouts.items():
            if (fd, name) in done:
                continue
            t = time.time()
            r = train.train_eval(fd, S, iters=5000, seed=0, data=data)
            r.update(frame=fd, layout=name, n=len(S), cams=S, proxy=fq.views(S).tolist(), time=time.time() - t)
            open(OUT, "a").write(json.dumps(r) + "\n")
            print(fd, name, f"{np.mean(r['psnr_fg']):.2f}", f"{time.time() - t:.0f}s", flush=True)
