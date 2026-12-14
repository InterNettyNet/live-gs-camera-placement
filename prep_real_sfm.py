# Sparse init for real scenes with KNOWN poses: SIFT matches per camera pair, epipolar filter,
# triangulation, reprojection / depth checks. Stored per pair, so a layout initialises only from
# pairs of the cameras it actually uses (no information from unused cameras).
import itertools
import cv2
import numpy as np


def pair_points(imgs, K, c2w, near, far):
    """imgs: BGR uint8 list; returns {"p_i_j": points [n,3], "c_i_j": rgb [n,3]} for every camera pair."""
    K, c2w = K.astype(np.float64), c2w.astype(np.float64)
    n = len(c2w)
    sift = cv2.SIFT_create(nfeatures=6000)
    feats = [sift.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None) for im in imgs]
    P = [K @ np.linalg.inv(c)[:3] for c in c2w]
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def fundamental(i, j):
        T = np.linalg.inv(c2w[j]) @ c2w[i]  # cam i -> cam j
        R, t = T[:3, :3], T[:3, 3]
        tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
        Ki = np.linalg.inv(K)
        return Ki.T @ tx @ R @ Ki

    out = {}
    for i, j in itertools.combinations(range(n), 2):
        (ki, di), (kj, dj) = feats[i], feats[j]
        if di is None or dj is None:
            continue
        mt = [a for a, b in bf.knnMatch(di, dj, k=2) if a.distance < 0.75 * b.distance]
        if len(mt) < 8:
            continue
        xi = np.float64([ki[a.queryIdx].pt for a in mt]); xj = np.float64([kj[a.trainIdx].pt for a in mt])
        Fm = fundamental(i, j)
        hi, hj = np.c_[xi, np.ones(len(xi))], np.c_[xj, np.ones(len(xj))]
        Fx, Ftx = hi @ Fm.T, hj @ Fm
        samp = (hj * Fx).sum(1) ** 2 / (Fx[:, 0] ** 2 + Fx[:, 1] ** 2 + Ftx[:, 0] ** 2 + Ftx[:, 1] ** 2)
        ok = samp < 2.0**2
        if ok.sum() < 8:
            continue
        X = cv2.triangulatePoints(P[i], P[j], xi[ok].T, xj[ok].T)
        X = (X[:3] / X[3]).T
        good = np.ones(len(X), bool)
        for c, x in ((i, xi[ok]), (j, xj[ok])):
            w2c = np.linalg.inv(c2w[c]); pc = X @ w2c[:3, :3].T + w2c[:3, 3]
            uv = pc[:, :2] / pc[:, 2:3] @ K[:2, :2].T + K[:2, 2]
            good &= (pc[:, 2] > near * 0.5) & (pc[:, 2] < far * 1.5) & (np.linalg.norm(uv - x, axis=1) < 2.0)
        X, x = X[good], xi[ok][good]
        col = imgs[i][x[:, 1].astype(int).clip(0, imgs[i].shape[0] - 1), x[:, 0].astype(int).clip(0, imgs[i].shape[1] - 1)][:, ::-1] / 255.0
        out[f"p_{i}_{j}"], out[f"c_{i}_{j}"] = X.astype(np.float32), col.astype(np.float32)
    return out


if __name__ == "__main__":
    D = "data_real"
    m = dict(np.load(f"{D}/meta.npz"))
    imgs = [cv2.imread(f"{D}/cand/{i:02d}.png") for i in range(len(m["cand_c2w"]))]
    out = pair_points(imgs, m["K"], m["cand_c2w"], m["near"], m["far"])
    np.savez(f"{D}/pairs.npz", **out)
    cnt = [len(v) for k, v in out.items() if k.startswith("p_")]
    print("pairs", len(cnt), "points per pair: median", int(np.median(cnt)), "max", max(cnt), "total", sum(cnt))
