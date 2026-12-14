"""Camera planner for live Gaussian Splatting capture (no Blender, no training).

Given the venue (where people move, where viewers may look from, where cameras can go) and a target
quality, it returns the smallest camera count, its placement, and the predicted PSNR.

People are modelled as vertical cylinders placed at random in the capture area; visibility (field of view,
back-facing, occlusion by other people) is ray-cast analytically. Layout quality is the training-free proxy
Q (proxy.py); Q is mapped to PSNR with a calibration fitted to the trained runs (calibrate()).

    python planner.py --arc 180 --target 26              # stage: audience in front half
    python planner.py --arc 360 --target 26 --people 2   # arena
"""
import argparse, json, math
import numpy as np
import proxy

PERSON_R, PERSON_H = 0.2, 1.7


class Venue:
    def __init__(self, area_r=1.0, people=2, p_second=0.7, cam_r=4.0, cam_h=(1.0, 2.2), n_az=24, fov=55.0,
                 view_r=(3.0, 4.5), view_h=(0.8, 2.4), arc=360.0, arc_center=0.0, aim_h=0.9, view_az=24, view_grid=2,
                 n_pts=800):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})
        a = np.radians(np.arange(n_az) * 360 / n_az)
        self.cams = np.array([[cam_r * math.cos(t), cam_r * math.sin(t), h] for h in cam_h for t in a])  # index = h*n_az + az
        # dense viewer samples inside the viewer region (never a handful of random points: see paper, sec. 6.2)
        na = max(4, int(round(view_az * arc / 360)))
        az = np.radians(arc_center + (np.arange(na) + 0.5) / na * arc - arc / 2)
        rs, hs = np.linspace(*view_r, view_grid), np.linspace(*view_h, view_grid)
        self.viewers = np.array([[r * math.cos(t), r * math.sin(t), h] for r in rs for h in hs for t in az])
        self.front = [i for i, c in enumerate(self.cams) if self.in_arc(c)]

    def in_arc(self, p):
        d = (math.degrees(math.atan2(p[1], p[0])) - self.arc_center + 180) % 360 - 180
        return abs(d) <= self.arc / 2 + 1e-6

    def sample_state(self, rng):
        n = 1 + sum(rng.random() < self.p_second for _ in range(self.people - 1))
        xy = []
        while len(xy) < n:
            r, t = self.area_r * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
            p = np.array([r * math.cos(t), r * math.sin(t)])
            if all(np.linalg.norm(p - q) > 2.2 * PERSON_R for q in xy):
                xy.append(p)
        return np.array(xy)

    def surface(self, xy, rng, n=1500):
        """Area-weighted points on each cylinder (side + top) with normals."""
        side, top = 2 * math.pi * PERSON_R * PERSON_H, math.pi * PERSON_R**2
        k = rng.integers(len(xy), size=n)
        is_top = rng.random(n) < top / (side + top)
        t = rng.uniform(0, 2 * math.pi, n)
        r = np.where(is_top, PERSON_R * np.sqrt(rng.random(n)), PERSON_R)
        z = np.where(is_top, PERSON_H, rng.uniform(0, PERSON_H, n))
        P = np.c_[xy[k, 0] + r * np.cos(t), xy[k, 1] + r * np.sin(t), z]
        N = np.where(is_top[:, None], [0, 0, 1], np.c_[np.cos(t), np.sin(t), np.zeros(n)])
        return P, N, k

    def visible(self, P, N, owner, xy, eye):
        """[P] bool: in a camera aimed at the area centre (fov), front-facing, not hidden by another person."""
        d = eye - P
        dist = np.linalg.norm(d, axis=1)
        ok = (d * N).sum(1) > 0
        axis = np.array([0, 0, self.aim_h]) - eye; axis /= np.linalg.norm(axis)
        half_diag = math.atan(math.tan(math.radians(self.fov / 2)) * math.sqrt(2))  # square image: corner half-angle
        ok &= (-d / dist[:, None] @ axis) > math.cos(half_diag)
        for j, c in enumerate(xy):  # occlusion by person j (2D segment-circle test, then height check)
            o, v = P[:, :2] - c, d[:, :2]
            a, b, cc = (v * v).sum(1), 2 * (o * v).sum(1), (o * o).sum(1) - PERSON_R**2
            disc = b * b - 4 * a * cc
            s = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a + 1e-12)
            zc = P[:, 2] + s * d[:, 2]
            hit = (disc > 0) & (s > 1e-3) & (s < 1) & (zc < PERSON_H) & (owner != j)
            ok &= ~hit
        return ok

    def metas(self, n_states=8, seed=0):
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(n_states):
            xy = self.sample_state(rng)
            P, N, k = self.surface(xy, rng, self.n_pts)
            m = {"pts": P, "vis_cand": np.stack([self.visible(P, N, k, xy, c) for c in self.cams], 1),
                 "vis_test": np.stack([self.visible(P, N, k, xy, v) for v in self.viewers], 1)}
            for key, X in (("cand_c2w", self.cams), ("test_c2w", self.viewers)):
                T = np.tile(np.eye(4), (len(X), 1, 1)); T[:, :3, 3] = X; m[key] = T
            out.append(m)
        return out


def ring(v, n):
    return sorted({(i % len(v.cam_h)) * v.n_az + round(i * v.n_az / n) % v.n_az for i in range(n)})


def arc_ring(v, n):
    """Hand rule: n cameras evenly over the viewer arc (heights alternating)."""
    if v.arc >= 360:
        return ring(v, n)
    az = sorted({int(round(((v.arc_center - v.arc / 2 + i * v.arc / max(n - 1, 1)) % 360) / (360 / v.n_az))) % v.n_az for i in range(n)})
    S = sorted({(i % len(v.cam_h)) * v.n_az + a for i, a in enumerate(az)})
    return S if len(S) == n else ring(v, n)


class Calibration:
    """PSNR ~ quadratic(Q). mean PSNR from mean q, lower-decile PSNR from CVaR0.2 of q."""
    def __init__(self, path="planner_calibration.json"):
        c = json.load(open(path))
        self.mean, self.p10 = np.array(c["mean"]), np.array(c["p10"])

    def __call__(self, qv, arc=360.0):
        qv, s = np.sort(qv), 1 - arc / 360
        f = lambda c, q: float(c[0] * q * q + c[1] * q + c[2] + c[3] * s)
        return f(self.mean, qv.mean()), f(self.p10, qv[: max(1, len(qv) // 5)].mean())


def plan(v, target, metric="mean", n_max=16, seed=0, calib=None, iters=1000):
    calib = calib or Calibration()
    ms = v.metas(seed=seed)
    fast = ViewerFast(ms)
    key = "pred_mean" if metric == "mean" else "pred_p10"
    rows, best = [], dict.fromkeys(("ring360", "arc_ring", "optimized"))
    for n in range(2, n_max + 1):
        hand = arc_ring(v, n)
        cands = [("ring360", ring(v, n)), ("arc_ring", hand)]
        if best["optimized"] is None:  # anneal only until the optimized layout reaches the target (the slow part)
            cands.append(("optimized", proxy.anneal(fast, hand, iters=iters, n_az=v.n_az, n_h=len(v.cam_h), seed=seed)[0]))
        for name, L in cands:
            mu, p10 = calib(fast.views(L), v.arc)
            r = dict(n=n, layout=name, cams=L, pred_mean=round(mu, 2), pred_p10=round(p10, 2))
            rows.append(r)
            if best[name] is None and r[key] >= target:
                best[name] = r
        if all(best.values()):
            break
    return rows, best


class ViewerFast(proxy.Fast):
    """proxy.Fast with the venue's dense viewer samples as viewers."""
    def __init__(self, ms, sigma=20.0):
        self.s2 = 2 * sigma**2
        self.st = []
        for m in ms:
            vt = m["vis_test"]; keep = vt.any(1)
            dc, dt = proxy.dirs(m["pts"][keep], m["cand_c2w"]), proxy.dirs(m["pts"][keep], m["test_c2w"])
            vc = m["vis_cand"][keep]
            cos = np.where(vc[:, None, :], np.einsum("pjd,pcd->pjc", dt, dc), -2).astype(np.float32)
            self.st.append((cos, vc, vt[keep], vt[keep].sum(0)))


def draw(v, S, path, title):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    t = np.radians(np.linspace(v.arc_center - v.arc / 2, v.arc_center + v.arc / 2, 100))
    ax.fill(np.r_[v.view_r[0] * np.cos(t), v.view_r[1] * np.cos(t[::-1])], np.r_[v.view_r[0] * np.sin(t), v.view_r[1] * np.sin(t[::-1])], color="#e7f1fb")
    c = np.linspace(0, 2 * np.pi, 100)
    ax.plot((v.area_r + PERSON_R) * np.cos(c), (v.area_r + PERSON_R) * np.sin(c), "--", color="#8c8c8c", lw=0.8)
    ax.scatter(v.cams[:, 0], v.cams[:, 1], s=5, color="#c8c8c8")
    for i in S:
        h = i // v.n_az
        ax.scatter(*v.cams[i, :2], s=30, color=["#333333", "#1f6fd1", "#d1731f"][h % 3], zorder=3)
        ax.annotate(f"{v.cam_h[h]:.1f}m", v.cams[i, :2] * 1.12, fontsize=5, ha="center", va="center")
    lim = max(v.view_r[1], v.cam_r) * 1.2
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=8)
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=float, default=26.0, help="target PSNR [dB] (calibrated to the paper's setup)")
    ap.add_argument("--metric", choices=["mean", "p10"], default="mean", help="mean over views, or lower decile")
    ap.add_argument("--arc", type=float, default=360.0, help="viewer arc [deg] (360 = all around, 180 = stage)")
    ap.add_argument("--arc-center", type=float, default=0.0, help="direction of the audience [deg]")
    ap.add_argument("--people", type=int, default=2, help="max people in the area")
    ap.add_argument("--area-r", type=float, default=1.0, help="radius people move in [m]")
    ap.add_argument("--cam-r", type=float, default=4.0, help="camera ring radius [m]")
    ap.add_argument("--margin", type=float, default=0.0,
                    help="safety margin [dB] added to the target; on fresh states predictions were 0.6 dB off on average (+0.4 dB optimistic)")
    ap.add_argument("--n-max", type=int, default=16)
    ap.add_argument("--mbps-per-cam", type=float, default=8.0, help="stream bitrate per camera, for the bandwidth estimate")
    ap.add_argument("--out", default="plan")
    a = ap.parse_args()
    v = Venue(area_r=a.area_r, people=a.people, cam_r=a.cam_r, arc=a.arc, arc_center=a.arc_center)
    rows, best = plan(v, a.target + a.margin, a.metric, a.n_max)
    print(f"target {a.metric} PSNR >= {a.target} dB (+{a.margin} dB margin), viewer arc {a.arc:g} deg, up to {a.people} people"
          f"  [validated prediction error: mean ~0.6 dB, p10 ~1.1 dB]")
    for name, r in best.items():
        if r is None:
            print(f"  {name:9s}: not reached with <= {a.n_max} cameras")
        else:
            print(f"  {name:9s}: N={r['n']:2d}  predicted mean {r['pred_mean']} dB / p10 {r['pred_p10']} dB  "
                  f"bandwidth ~{r['n'] * a.mbps_per_cam:.0f} Mbit/s  cameras {r['cams']}")
    rec = recommend(best, "pred_mean" if a.metric == "mean" else "pred_p10")
    if rec:
        print(f"recommended: {rec['layout']} with {rec['n']} cameras {rec['cams']}")
    json.dump(dict(args=vars(a), best=best, recommended=rec, all=rows), open(f"{a.out}.json", "w"), indent=1)
    if rec:
        draw(v, rec["cams"], f"{a.out}.png", f"{rec['n']} cameras ({rec['layout']}), predicted {rec['pred_mean']} dB")
    print(f"wrote {a.out}.json" + (f", {a.out}.png" if rec else ""))


def recommend(best, key):
    """Evenly spaced over the audience arc, unless the optimized layout needs at least 2 fewer cameras.
    Optimizing helped when cameras were scarce, but with the target needing many cameras it was no better than
    even spacing (paper, sec. 6.4 and 6.9); even spacing is also the more robust choice under prediction error."""
    even, opt = best["arc_ring"] or best["ring360"], best["optimized"]
    if opt and (even is None or opt["n"] <= even["n"] - 2):
        return opt
    return even or opt


if __name__ == "__main__":
    main()
