# Proxy for the wider rig (experiment 4): cameras on several radii, so distance (resolution) matters.
#   Q      : as in proxy.py (angle to the nearest seeing camera, >= 2 cameras), evaluated with matrices
#   Q_res  : the same, but each camera's angle score is multiplied by min(1, d_viewer / d_camera): a camera farther
#            from the point than the viewer samples it more coarsely than the viewer needs
# Candidate index = row * 24 + azimuth, row = radius_index * 2 + height_index (see make_scene.py RADII).
import numpy as np
import proxy

N_AZ = 24


def gmat(pts, cam_c2w, view_c2w, vis_cam, sigma=20.0, res=False):
    """[P, J, C] score of camera c for viewer j at point p (0 where c does not see p)."""
    dc, dv = proxy.dirs(pts, cam_c2w), proxy.dirs(pts, view_c2w)
    ang = np.degrees(np.arccos(np.clip(np.einsum("pjd,pcd->pjc", dv, dc), -1, 1)))
    g = np.exp(-ang ** 2 / (2 * sigma ** 2))
    if res:
        d_c = np.linalg.norm(cam_c2w[None, :, :3, 3] - pts[:, None], axis=-1)    # [P,C]
        d_v = np.linalg.norm(view_c2w[None, :, :3, 3] - pts[:, None], axis=-1)   # [P,J]
        g *= np.minimum(1.0, d_v[:, :, None] / d_c[:, None, :])
    return np.where(vis_cam[:, None, :], g, 0.0).astype(np.float32)


class Fast:
    """Per-(state, viewer) proxy for camera sets S; views = "opt" (48 optimiser samples) or "test"."""
    def __init__(self, ms, views="opt", res=False, sigma=20.0, npts=2000, seed=0):
        self.st = []
        rng = np.random.default_rng(seed)
        for m in ms:
            vpos, vt = (m["opt_c2w"], m["vis_opt"]) if views == "opt" else (m["test_c2w"], m["vis_test"])
            keep = np.nonzero(vt.any(1))[0]
            if npts and len(keep) > npts:
                keep = np.sort(rng.choice(keep, npts, replace=False))
            G = np.ascontiguousarray(gmat(m["pts"][keep], m["cand_c2w"], vpos, m["vis_cand"][keep], sigma, res).transpose(2, 0, 1))  # [C,P,J]
            self.st.append((G, m["vis_cand"][keep], vt[keep], np.maximum(vt[keep].sum(0), 1)))

    def views(self, S):
        out = []
        for G, vc, vt, cnt in self.st:
            g = G[S].max(0) * (vc[:, S].sum(1) >= 2)[:, None]
            out.append((g * vt).sum(0) / cnt)
        return np.concatenate(out)

    def mean(self, S):
        return float(self.views(S).mean())

    def cvar(self, S, a=0.2):
        v = np.sort(self.views(S))
        return v[: max(1, int(len(v) * a))].mean()


def ring(n, ri):
    """n cameras evenly in azimuth on radius index ri, heights alternating."""
    return sorted({(ri * 2 + i % 2) * N_AZ + round(i * N_AZ / n) % N_AZ for i in range(n)})


def describe(S):
    """'r<ri>h<hi>@az' summary of a layout."""
    return [f"r{(c // N_AZ) // 2}h{(c // N_AZ) % 2}@{(c % N_AZ) * 15}" for c in S]


if __name__ == "__main__":  # self-check on a rendered wide-rig state
    import sys
    m = dict(np.load(sys.argv[1] if len(sys.argv) > 1 else "data6/f0/meta.npz"))
    assert len(m["cand_c2w"]) == 6 * N_AZ and all(len(ring(n, r)) == n for n in (4, 6, 8, 12) for r in range(3))
    f, fr = Fast([m], "opt"), Fast([m], "opt", res=True)
    for r in range(3):
        print("ring8 radius", r, "Q", round(f.mean(ring(8, r)), 3), "Q_res", round(fr.mean(ring(8, r)), 3))
    assert fr.mean(ring(8, 2)) < f.mean(ring(8, 2)), "far ring must lose under the resolution term"
    assert f.mean(list(range(6 * N_AZ))) >= f.mean(ring(8, 1))
    print("ok")
