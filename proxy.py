# Training-free quality proxy and camera layouts.
import numpy as np

N_AZ = 24  # rig: index = h*24 + az, h in {0 low, 1 high}


def dirs(pts, c2w):
    d = c2w[None, :, :3, 3] - pts[:, None]  # [P,C,3] point -> camera
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def angle_gap(m, S):
    """theta[p,j]: angle between viewer ray j and nearest selected camera that sees p (inf if none)."""
    dc, dt = dirs(m["pts"], m["cand_c2w"][S]), dirs(m["pts"], m["test_c2w"])
    cos = np.einsum("pjd,pcd->pjc", dt, dc)
    cos = np.where(m["vis_cand"][:, None, S], cos, -2)
    th = np.degrees(np.arccos(np.clip(cos.max(-1), -1, 1)))
    th[cos.max(-1) < -1.5] = np.inf
    return th  # [P,J]


def score(m, S, sigma=20.0):
    """Per-test-view proxy in [0,1]: mean over points seen by view j of exp(-theta^2/2sigma^2) * [>=2 cams see p]."""
    th = angle_gap(m, S)
    multi = m["vis_cand"][:, S].sum(1) >= 2
    g = np.exp(-(th**2) / (2 * sigma**2)) * multi[:, None]
    vt = m["vis_test"]
    return (g * vt).sum(0) / np.maximum(vt.sum(0), 1)  # [J]


def greedy(ms, n, pool=48):
    """Add the camera that most raises the mean proxy over all frames (training-free placement)."""
    S = []
    for _ in range(n):
        best = max((c for c in range(pool) if c not in S),
                   key=lambda c: np.mean([score(m, S + [c]).mean() for m in ms]))
        S.append(best)
    return S


def ring(n):
    return sorted({(i % 2) * N_AZ + round(i * N_AZ / n) % N_AZ for i in range(n)})


FRONT_AZ = list(range(18, 24)) + list(range(0, 7))  # azimuth -90..+90 deg
FRONT = [h * N_AZ + a for h in (0, 1) for a in FRONT_AZ]


def ring_front(n):
    """N cameras spread evenly over the front 180-degree arc, heights alternating."""
    S = sorted({(i % 2) * N_AZ + FRONT_AZ[round(i * 12 / (n - 1))] for i in range(n)})
    assert len(S) == n, S
    return S


def random_layout(n, seed):
    return sorted(np.random.default_rng(seed).choice(2 * N_AZ, n, replace=False).tolist())


if __name__ == "__main__":
    assert len(ring(8)) == 8 and len(set(ring(24))) == 24
    m = dict(np.load("data/f0/meta.npz"))
    s_full, s_few = score(m, list(range(48))).mean(), score(m, ring(4)).mean()
    print("proxy all48", s_full, "ring4", s_few)
    assert s_full > s_few


class Fast:
    """Precomputed cos/visibility over all 48 candidates for a set of states, restricted to `views`."""
    def __init__(self, ms, views, sigma=20.0):
        """views: slice of test viewers, or "cand" = use the 48 evenly spaced rig slots as dense viewer samples."""
        self.s2 = 2 * sigma**2
        self.st = []
        for m in ms:
            if isinstance(views, str) or isinstance(views, list):  # rig slots as dense viewer samples
                vi = list(range(2 * N_AZ)) if isinstance(views, str) else views
                vpos, vt = m["cand_c2w"][vi], m["vis_cand"][:, vi]
            else:
                vpos, vt = m["test_c2w"][views], m["vis_test"][:, views]
            keep = vt.any(1)
            dc, dt = dirs(m["pts"][keep], m["cand_c2w"]), dirs(m["pts"][keep], vpos)
            vc = m["vis_cand"][keep]
            cos = np.where(vc[:, None, :], np.einsum("pjd,pcd->pjc", dt, dc), -2).astype(np.float32)
            self.st.append((cos, vc, vt[keep], vt[keep].sum(0)))

    def views(self, S):
        """Per-view proxy for every (state, view), concatenated."""
        out = []
        for cos, vc, vt, cnt in self.st:
            best = cos[:, :, S].max(-1)
            g = np.exp(-np.degrees(np.arccos(np.clip(best, -1, 1))) ** 2 / self.s2) * (best > -1.5)
            g *= (vc[:, S].sum(1) >= 2)[:, None]
            out.append((g * vt).sum(0) / np.maximum(cnt, 1))
        return np.concatenate(out)

    def cvar(self, S, a=0.2):  # mean of the worst a-fraction of (state, view) pairs
        v = np.sort(self.views(S))
        return v[: max(1, int(len(v) * a))].mean()


def anneal(fast, S0, iters=2000, T0=0.01, T1=1e-4, seed=0, pool=None, n_az=N_AZ, n_h=2):
    """Simulated annealing from S0; a move shifts one camera to a neighbouring rig slot
    (or, with `pool`, swaps one camera for any unused camera in the pool)."""
    rng = np.random.default_rng(seed)
    S, J = list(S0), fast.cvar(S0)
    best = (J, list(S))
    for t in range(iters):
        T = T0 * (T1 / T0) ** (t / iters)
        i = rng.integers(len(S))
        if pool is not None:
            c = int(rng.choice(pool))
        else:
            h, az = divmod(S[i], n_az)
            if n_h > 1 and rng.random() < 0.25:
                h = 1 - h if n_h == 2 else (h + rng.integers(1, n_h)) % n_h  # 2 heights: same RNG stream as before
            else:
                az = (az + rng.choice([-2, -1, 1, 2])) % n_az
            c = h * n_az + az
        if c in S:
            continue
        S2 = S[:i] + [c] + S[i + 1:]
        J2 = fast.cvar(S2)
        if J2 > J or rng.random() < np.exp((J2 - J) / T):
            S, J = S2, J2
            if J > best[0]:
                best = (J, list(S))
    return sorted(int(c) for c in best[1]), best[0]
