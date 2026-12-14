# Real 360-degree data: CMU Panoptic Studio, sequence 171204_pose1_sample (31 HD cameras on a dome, one person).
# Per state (= one HD frame): undistorted images resampled to one shared K at 480x270, 7 held-out viewer cameras
# spread over the dome, 24 candidates, subject masks for the viewers and the proxy's surface points, both from the
# released 3D skeleton (capsules; images are cut out with it and stored as RGBA on black, like the synthetic data:
# the bare dome walls cannot be reconstructed from a sparse rig and their floaters would dominate), and per-pair triangulated points for initialisation (prep_real_sfm.pair_points).
# python prep_panoptic.py data_panoptic/raw data_panoptic
import glob, json, os, sys, tarfile
import cv2
import numpy as np
from prep_real_sfm import pair_points

SRC, OUT = sys.argv[1], sys.argv[2]
W, H, DS, N_STATES, N_TEST = 480, 270, 4, 8, 7
rng = np.random.default_rng(0)

cams = sorted((c for c in json.load(open(glob.glob(f"{SRC}/calibration_*.json")[0]))["cameras"] if c["type"] == "hd"),
              key=lambda c: c["name"])
c2w = []
for c in cams:
    w2c = np.eye(4); w2c[:3, :3] = np.array(c["R"]); w2c[:3, 3] = np.array(c["t"]).ravel() / 100.0   # cm -> m
    c2w.append(np.linalg.inv(w2c))
c2w = np.array(c2w, np.float32)
f = np.mean([(c["K"][0][0] + c["K"][1][1]) / 2 for c in cams]) / DS
K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], np.float32)
Kfull = K.copy(); Kfull[:2] *= DS

# held-out viewers: farthest-point sampling of the viewing directions from the dome centre (world y is down)
C = c2w[:, :3, 3]; ctr = np.array([C[:, 0].mean(), 0.0, C[:, 2].mean()])
u = (C - ctr - [0, -1.0, 0]); u /= np.linalg.norm(u, axis=1, keepdims=True)
test = [int(np.argmin(np.abs(np.arctan2(u[:, 2], u[:, 0]))))]
while len(test) < N_TEST:
    test.append(int(np.argmax(np.min(u @ u[test].T * -1 + 1, axis=1) * (~np.isin(np.arange(len(u)), test)))))
cand = [i for i in range(len(cams)) if i not in test]

# skeleton (COCO-19) -> capsules -> surface points with normals
BONES = [(0, 2, .15), (0, 3, .06), (0, 9, .06), (3, 4, .05), (4, 5, .045), (9, 10, .05), (10, 11, .045),
         (2, 6, .10), (2, 12, .10), (6, 7, .075), (7, 8, .06), (12, 13, .075), (13, 14, .06)]


def surface(joints, n):
    J = joints[:, :3] / 100.0
    head = J[[1, 15, 16, 17, 18]][joints[[1, 15, 16, 17, 18], 3] > 0.1].mean(0) if (joints[[1, 15, 16, 17, 18], 3] > 0.1).any() else J[0] + [0, -0.2, 0]
    caps = [(J[a], J[b], r) for a, b, r in BONES if joints[a, 3] > 0.1 and joints[b, 3] > 0.1] + [(head, head, 0.11)]
    for e, w in ((4, 5), (10, 11)):  # hands: extend the forearm by 18 cm
        if joints[e, 3] > 0.1 and joints[w, 3] > 0.1:
            d = J[w] - J[e]; caps.append((J[w], J[w] + 0.18 * d / np.linalg.norm(d), 0.05))
    caps += [(J[a], J[a] + [0, 0.03, 0], 0.07) for a in (8, 14) if joints[a, 3] > 0.1]  # feet
    area = np.array([2 * np.pi * r * np.linalg.norm(b - a) + 4 * np.pi * r * r for a, b, r in caps])
    k = rng.choice(len(caps), n, p=area / area.sum())
    P, N = np.zeros((n, 3)), np.zeros((n, 3))
    for i, (a, b, r) in enumerate(caps):
        s = np.nonzero(k == i)[0]
        t = rng.random(len(s))[:, None]; d = rng.normal(size=(len(s), 3)); ax = b - a
        if np.linalg.norm(ax) > 1e-6:
            ax_n = ax / np.linalg.norm(ax); d -= (d @ ax_n)[:, None] * ax_n
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        P[s], N[s] = a + t * ax + r * d, d
    return P.astype(np.float32), N.astype(np.float32)


def project(P, cw, w=W, h=H, k=K):
    w2c = np.linalg.inv(cw); pc = P @ w2c[:3, :3].T + w2c[:3, 3]
    uv = pc[:, :2] / pc[:, 2:3] @ k[:2, :2].T + k[:2, 2]
    return uv, pc[:, 2]


def visibility(P, N, dense, cams_c2w):
    """In frame, facing the camera, and not behind other skeleton surface (z-buffer of the dense points at 1/2 res)."""
    vis = np.zeros((len(P), len(cams_c2w)), bool)
    for ci, cw in enumerate(cams_c2w):
        uvd, zd = project(dense, cw); zb = np.full((H // 2, W // 2), np.inf)
        ok = (zd > 0) & (uvd[:, 0] >= 0) & (uvd[:, 0] < W) & (uvd[:, 1] >= 0) & (uvd[:, 1] < H)
        np.minimum.at(zb, ((uvd[ok, 1] / 2).astype(int), (uvd[ok, 0] / 2).astype(int)), zd[ok])
        uv, z = project(P, cw)
        inf = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        facing = ((cw[:3, 3] - P) * N).sum(1) > 0
        zz = np.full(len(P), -np.inf); zz[inf] = zb[(uv[inf, 1] / 2).astype(int), (uv[inf, 0] / 2).astype(int)]
        vis[:, ci] = inf & facing & (z <= zz + 0.04)
    return vis


def mask(dense, cw):
    uv, z = project(dense, cw); ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    m = np.zeros((H, W), np.uint8); m[uv[ok, 1].astype(int), uv[ok, 0].astype(int)] = 255
    return cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), np.ones((9, 9), np.uint8))


def look_at(pos, tgt):  # OpenCV c2w, world y down
    fwd = tgt - pos; fwd /= np.linalg.norm(fwd); rt = np.cross(fwd, [0, -1.0, 0]); rt /= np.linalg.norm(rt)
    m = np.eye(4, dtype=np.float32); m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = rt, np.cross(fwd, rt), fwd, pos
    return m


tf = tarfile.open(f"{SRC}/hdPose3d_stage1_coco19.tar")
poses = {int(os.path.basename(n)[12:20]): n for n in tf.getnames() if n.endswith(".json")}
caps = [cv2.VideoCapture(f"{SRC}/hd_00_{int(c['name'][3:]):02d}.mp4") for c in cams]
nvid = min(int(v.get(cv2.CAP_PROP_FRAME_COUNT)) for v in caps)
avail = [k for k in sorted(poses) if k < nvid and json.load(tf.extractfile(poses[k]))["bodies"]]
frames = [avail[i] for i in np.linspace(0, len(avail) - 1, N_STATES).round().astype(int)]
print(f"{len(cams)} HD cams, video frames {nvid}, pose frames {len(poses)} ({min(poses)}-{max(poses)}), states {frames}")
print("test cams", [cams[i]["name"] for i in test])

maps = [cv2.initUndistortRectifyMap(np.array(c["K"]), np.array(c["distCoef"]), None, Kfull, (W * DS, H * DS), cv2.CV_32FC1) for c in cams]
for s, fr in enumerate(frames):
    d = f"{OUT}/f{s}"
    for g in ("cand", "test"):
        os.makedirs(f"{d}/{g}", exist_ok=True)
    imgs = []
    for i, v in enumerate(caps):
        v.set(cv2.CAP_PROP_POS_FRAMES, fr); ok, im = v.read(); assert ok, (i, fr)
        imgs.append(cv2.resize(cv2.remap(im, *maps[i], cv2.INTER_LINEAR), (W, H), interpolation=cv2.INTER_AREA))
    body = json.load(tf.extractfile(poses[fr]))["bodies"][0]
    joints = np.array(body["joints19"], np.float32).reshape(-1, 4)
    pts, nrm = surface(joints, 4000); dense, _ = surface(joints, 60000)
    centre = joints[2, :3] / 100.0
    opt = np.array([look_at(np.array([ctr[0] + r * np.cos(a), -h, ctr[2] + r * np.sin(a)]), centre)
                    for k_ in range(48) for a, r, h in [(2 * np.pi * (k_ % 24) / 24 + (np.pi / 24) * (k_ // 24), 2.4, (1.3, 2.4)[k_ % 2])]])
    for g, ids in (("cand", cand), ("test", test)):
        for j, i in enumerate(ids):
            a = mask(dense, c2w[i])
            cv2.imwrite(f"{d}/{g}/{j:02d}.png", np.dstack([imgs[i] * (a[..., None] > 0), a]))
    np.savez(f"{d}/meta.npz", K=K, cand_c2w=c2w[cand], test_c2w=c2w[test], opt_c2w=opt.astype(np.float32),
             pts=pts, nrm=nrm, vis_cand=visibility(pts, nrm, dense, c2w[cand]), vis_test=visibility(pts, nrm, dense, c2w[test]),
             vis_opt=visibility(pts, nrm, dense, opt), cand_ids=cand, test_ids=test, hd_frame=fr, scene_scale=3.0)
    pp = pair_points([imgs[i] for i in cand], K, c2w[cand], 0.5, 6.0)
    np.savez(f"{d}/pairs.npz", **pp)
    print(f"state {s} (hd frame {fr}): pairs {sum(k.startswith('p_') for k in pp)}, points {sum(len(v) for k, v in pp.items() if k.startswith('p_'))}", flush=True)
