# Initial points for a real-data layout S: triangulated points of camera pairs inside S (+ optional random fill).
import itertools
import numpy as np

_pairs = {}


def init_for(m, S, fill_per_cam=0, seed=0, min_pts=0, pairs="data_real/pairs.npz"):
    if pairs not in _pairs:
        _pairs[pairs] = dict(np.load(pairs))
    pp = _pairs[pairs]
    P, C = [], []
    for i, j in itertools.combinations(sorted(S), 2):
        if f"p_{i}_{j}" in pp:
            P.append(pp[f"p_{i}_{j}"]); C.append(pp[f"c_{i}_{j}"])
    have = sum(len(x) for x in P)
    if have < min_pts:  # very few matches (few cameras): top up with frustum-random points of the same cameras
        fill_per_cam = max(fill_per_cam, -(-(min_pts - have) // len(S)))
    if fill_per_cam:
        rng = np.random.default_rng(seed)
        for c in S:
            k = rng.choice(m["init_pts"].shape[1], fill_per_cam, replace=False)
            P.append(m["init_pts"][c][k]); C.append(m["init_rgb"][c][k])
    return np.concatenate(P).astype(np.float32), np.concatenate(C).astype(np.float32), 0.01
