# Per-frame 3DGS (gsplat) on a chosen camera subset, evaluated on viewer-region test views.
import math, os
import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

dev = "cuda"


def load(frame_dir):
    m = dict(np.load(os.path.join(frame_dir, "meta.npz")))
    rd = lambda g, n: np.stack([iio.imread(os.path.join(frame_dir, g, f"{i:02d}.png")) for i in range(n)])
    cand, test = rd("cand", len(m["cand_c2w"])), rd("test", len(m["test_c2w"]))
    if cand.shape[-1] == 3:  # real photos: no alpha, whole image counts
        cand, test = (np.concatenate([a, np.full(a.shape[:-1] + (1,), 255, a.dtype)], -1) for a in (cand, test))
    to_t = lambda a: torch.tensor(a[..., :3] / 255.0 * (a[..., 3:] / 255.0), dtype=torch.float32)  # on black
    return m, to_t(cand), to_t(test), torch.tensor(test[..., 3] > 0)


def ssim(a, b):  # a,b: [B,3,H,W]
    g = torch.exp(-((torch.arange(11, device=a.device) - 5.0) ** 2) / (2 * 1.5**2)); g = g / g.sum()
    w = (g[:, None] * g[None]).expand(3, 1, 11, 11)
    f = lambda x: F.conv2d(x, w, padding=5, groups=3)
    mu_a, mu_b = f(a), f(b)
    sa, sb, sab = f(a * a) - mu_a**2, f(b * b) - mu_b**2, f(a * b) - mu_a * mu_b
    C1, C2 = 0.01**2, 0.03**2
    return (((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a**2 + mu_b**2 + C1) * (sa + sb + C2))).mean((1, 2, 3))


_lp = None


def lpips_fn(x, y):  # x,y: [1,H,W,3] in [0,1]
    global _lp
    if _lp is None:
        import lpips
        _lp = lpips.LPIPS(net="alex", verbose=False).to(dev)
    return _lp(x.permute(0, 3, 1, 2) * 2 - 1, y.permute(0, 3, 1, 2) * 2 - 1).item()


def render(p, w2c, K, W, H):
    img, _, info = rasterization(p["means"], F.normalize(p["quats"], dim=-1), torch.exp(p["scales"]),
                                 torch.sigmoid(p["opacities"]), torch.sigmoid(p["colors"]),
                                 w2c, K, W, H, packed=False)
    return img, info


def train_eval(frame_dir, cams, iters=7000, seed=0, data=None, with_lpips=False, return_model=False, init=None):
    torch.manual_seed(seed); np.random.seed(seed)
    m, cand, test, test_mask = data or load(frame_dir)
    H, W = cand.shape[1:3]
    K = torch.tensor(m["K"], device=dev)[None]
    w2c_c = torch.linalg.inv(torch.tensor(m["cand_c2w"][cams], device=dev))
    gt = cand[cams].to(dev)
    if init is not None:  # explicit (points, rgb, initial scale), e.g. triangulated from the selected cameras
        means = torch.tensor(init[0], device=dev)
        colors = torch.logit(torch.tensor(init[1], device=dev).clamp(0.02, 0.98))
        n0, s0 = len(means), float(init[2])
    elif "init_pts" in m:  # real scenes: frustum-random points with pixel colours (no SfM, see paper)
        means = torch.tensor(m["init_pts"][cams].reshape(-1, 3), device=dev)  # pools of the selected cameras only
        colors = torch.logit(torch.tensor(m["init_rgb"][cams].reshape(-1, 3), device=dev).clamp(0.02, 0.98))
        n0, s0 = len(means), float(m["init_scale"])
    else:  # synthetic: random init inside the capture region (no SfM: sparse rigs make SfM unreliable)
        n0, s0 = 30000, 0.02
        lo, hi = torch.tensor([-1.6, -1.6, 0.0], device=dev), torch.tensor([1.6, 1.6, 1.9], device=dev)
        means, colors = lo + (hi - lo) * torch.rand(n0, 3, device=dev), torch.zeros(n0, 3, device=dev)
    p = torch.nn.ParameterDict({
        "means": means,
        "scales": torch.full((n0, 3), math.log(s0), device=dev),
        "quats": F.normalize(torch.randn(n0, 4, device=dev), dim=-1),
        "opacities": torch.full((n0,), -2.0, device=dev),
        "colors": colors,
    })
    lr = dict(means=1.6e-4 * 3, scales=5e-3, quats=1e-3, opacities=5e-2, colors=2.5e-3 * 4)
    opt = {k: torch.optim.Adam([{"params": p[k], "lr": lr[k], "name": k}], eps=1e-15) for k in p}
    strat = DefaultStrategy(refine_start_iter=500, refine_stop_iter=int(iters * 0.7), reset_every=3000,
                            refine_every=100, verbose=False)
    strat.check_sanity(p, opt)
    st = strat.initialize_state(scene_scale=float(m.get("scene_scale", 1.6)))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt["means"], gamma=0.01 ** (1 / iters))
    if "near" in m:  # real forward-facing rigs: kill near-camera floaters (in front of the scene's near bound)
        fwd = torch.tensor(m["cand_c2w"][:, :3, 2].mean(0), device=dev, dtype=torch.float32); fwd = fwd / fwd.norm()
        c0 = torch.tensor(m["cand_c2w"][:, :3, 3].mean(0), device=dev, dtype=torch.float32)
        near_lim = 0.7 * float(m["near"])
    for step in range(iters):
        if "near" in m and step % 100 == 0:
            with torch.no_grad():
                bad = (p["means"] - c0) @ fwd < near_lim
                p["opacities"][bad] = -10.0  # pruned by the strategy's opacity test at its next refine step
        i = np.random.randint(len(cams))
        img, info = render(p, w2c_c[i:i + 1], K, W, H)
        strat.step_pre_backward(p, opt, st, step, info)
        x, y = img.permute(0, 3, 1, 2), gt[i:i + 1].permute(0, 3, 1, 2)
        loss = 0.8 * (x - y).abs().mean() + 0.2 * (1 - ssim(x, y)).mean()
        loss.backward()
        for o in opt.values():
            o.step(); o.zero_grad(set_to_none=True)
        sched.step()
        strat.step_post_backward(p, opt, st, step, info, packed=False)
    with torch.no_grad():
        w2c_t = torch.linalg.inv(torch.tensor(m["test_c2w"], device=dev))
        psnr, psnr_fg, ss, lp = [], [], [], []
        for j in range(len(w2c_t)):
            img, _ = render(p, w2c_t[j:j + 1], K, W, H)
            x, y = img.clamp(0, 1), test[j:j + 1].to(dev)
            se = ((x - y) ** 2).mean(-1)[0]
            fg = F.max_pool2d(test_mask[j][None, None].float().to(dev), 9, 1, 4)[0, 0] > 0  # dilated object mask
            psnr.append(-10 * math.log10(se.mean().item() + 1e-12))
            psnr_fg.append(-10 * math.log10(se[fg].mean().item() + 1e-12))
            ss.append(ssim(x.permute(0, 3, 1, 2), y.permute(0, 3, 1, 2)).item())
            if with_lpips:
                lp.append(lpips_fn(x, y))
    out = dict(psnr=psnr, psnr_fg=psnr_fg, ssim=ss, lpips=lp, n_gs=len(p["means"]), iters=iters)
    return (out, p) if return_model else out


if __name__ == "__main__":  # smoke check: dense rig on frame 0 should reconstruct well
    import time
    t = time.time()
    r = train_eval("data/f0", list(range(0, 48, 2)), iters=3000)
    print(f"{time.time() - t:.0f}s  psnr_fg={np.mean(r['psnr_fg']):.2f} ssim={np.mean(r['ssim']):.3f} n={r['n_gs']}")
    assert np.mean(r["psnr_fg"]) > 22, "dense rig should reconstruct the subject"
