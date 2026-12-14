# Real-data preparation (Neural 3D Video, cook_spinach): one synchronized frame per camera, OpenCV poses,
# held-out viewer cameras spread over the arc, and a per-camera pool of frustum-random init points
# (so a run initialises only from the cameras it actually uses).
import os, sys
import numpy as np
import imageio_ffmpeg
from PIL import Image

SRC, OUT = sys.argv[1], "data_real"
FRAME, DS, PTS_PER_CAM = 150, 4, 4000
rng = np.random.default_rng(0)

pb = np.load(f"{SRC}/poses_bounds.npy")
P, bounds = pb[:, :15].reshape(-1, 3, 5), pb[:, 15:]
H0, W0, f0 = P[0, :, 4]
# LLFF columns are [down, right, back] -> OpenCV [right, down, forward]
R = np.stack([P[:, :, 1], P[:, :, 0], -P[:, :, 2]], -1)
scale = 1.0 / bounds[:, 0].min()
c2w = np.tile(np.eye(4, dtype=np.float32), (len(P), 1, 1))
c2w[:, :3, :3], c2w[:, :3, 3] = R, P[:, :, 3] * scale
near, far = np.percentile(bounds[:, 0], 5) * scale, np.percentile(bounds[:, 1], 50) * scale

# order cameras along the rig arc (first principal axis of the centres); hold out 5 spread-out viewers
C = c2w[:, :3, 3]; u = (C - C.mean(0)) @ np.linalg.svd(C - C.mean(0))[2][0]
order = np.argsort(u)
test_ids = order[[2, 6, 10, 14, 18]].tolist()
cand_ids = [int(i) for i in order if i not in test_ids]  # 16 candidates, in arc order

W, H, f = int(W0) // DS, int(H0) // DS, f0 / DS
K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], np.float32)


def frame(cam):
    r = imageio_ffmpeg.read_frames(f"{SRC}/cam{cam:02d}.mp4")
    meta = next(r)
    for k, b in enumerate(r):
        if k == FRAME:
            a = np.frombuffer(b, np.uint8).reshape(meta["size"][1], meta["size"][0], 3)
            return np.array(Image.fromarray(a).resize((W, H), Image.BOX))
    raise RuntimeError(cam)


imgs = {}
for grp, ids in (("cand", cand_ids), ("test", test_ids)):
    os.makedirs(f"{OUT}/{grp}", exist_ok=True)
    for i, cam in enumerate(ids):
        imgs[cam] = frame(cam)
        Image.fromarray(imgs[cam]).save(f"{OUT}/{grp}/{i:02d}.png")

pool_p, pool_c = [], []
for cam in cand_ids:
    px, py = rng.uniform(0, W, PTS_PER_CAM), rng.uniform(0, H, PTS_PER_CAM)
    inv = rng.uniform(1 / far, 1 / near, PTS_PER_CAM)
    d = np.stack([(px - W / 2) / f, (py - H / 2) / f, np.ones_like(px)], -1) / inv[:, None]
    pool_p.append(d @ c2w[cam, :3, :3].T + c2w[cam, :3, 3])
    pool_c.append(imgs[cam][py.astype(int), px.astype(int)] / 255.0)
np.savez(f"{OUT}/meta.npz", K=K, cand_c2w=c2w[cand_ids], test_c2w=c2w[test_ids], cand_ids=cand_ids, test_ids=test_ids,
         init_pts=np.array(pool_p, np.float32), init_rgb=np.array(pool_c, np.float32), init_scale=0.01,
         scene_scale=float(np.linalg.norm(C * scale - (C * scale).mean(0), axis=1).max() * 1.1), near=near, far=far)
print("W,H", W, H, "near/far", round(near, 2), round(far, 2), "test", test_ids, "cand", cand_ids)
