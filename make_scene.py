# Blender script: synthetic dynamic scene (2 textured "people" moving in a disc region),
# renders 48 candidate rig cameras + 30 viewer-region test cameras per frame,
# and ray-casts visibility of sampled surface points for the training-free proxy.
# Run: blender -b -P make_scene.py -- <out_dir> [K seed]
# Wider placement space (experiment 4): env RADII="2.5,4,6" puts the 24x2 rig on each radius (index = (ri*2+h)*24+az),
# OPTVIEW=1 adds 48 viewer samples (visibility only, no images) for the optimiser, MOTION=biased draws up to 3 people
# around (0.7, 0) instead of 2 people uniform in the disc.
# Straight-line rig (experiment 6): env LINE=1 puts the 24x2 rig on the line x = 4, y in [-4, 4] (index = h*24 + pos,
# pos 0 at y = -4), every camera aimed at the stage centre, and adds the 26 front-arc slots of the 4 m ring
# (azimuth -90..+90 deg, both heights) as optimiser viewer samples (visibility only). Draws no extra random numbers,
# so with the same "K seed" the states and test viewers equal those of the ring scene.
import bpy, sys, math, os
import numpy as np
from mathutils import Vector, Matrix

OUT = sys.argv[sys.argv.index("--") + 1]
RES, LENS_DEG = 320, 55.0
N_AZ, RIG_R, RIG_H = 24, 4.0, (1.0, 2.2)
RADII = [float(x) for x in os.environ.get("RADII", str(RIG_R)).split(",")]
BIASED = os.environ.get("MOTION") == "biased"
N_TEST, N_PTS = 30, 4000
rng = np.random.default_rng(0)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
try:
    scene.render.engine = "CYCLES"
except TypeError as e:
    print(e)
scene.cycles.samples = 64
scene.cycles.use_denoising = True
prefs = bpy.context.preferences.addons["cycles"].preferences
for dev in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = dev
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == dev
        scene.cycles.device = "GPU"
        break
    except TypeError:
        continue
scene.render.resolution_x = scene.render.resolution_y = RES
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.view_settings.view_transform = "Standard"

world = bpy.data.worlds.new("w"); scene.world = world
world.use_nodes = True
bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs[0].default_value = (0.35, 0.35, 0.35, 1); bg.inputs[1].default_value = 1.0
for loc, e in (((3, -3, 5), 600), ((-4, 2, 4), 400)):
    l = bpy.data.lights.new("a", "AREA"); l.energy = e; l.size = 3
    o = bpy.data.objects.new("a", l); scene.collection.objects.link(o)
    o.location = loc; o.rotation_euler = (Vector((0, 0, 1)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()


def textured_mat(name, seed, kind):
    """Diffuse material with a high-frequency procedural texture (tests sampling)."""
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Roughness"].default_value = 0.85
    r = np.random.default_rng(seed)
    tex = nt.nodes.new("ShaderNodeTexChecker" if kind == 0 else "ShaderNodeTexNoise" if kind == 1 else "ShaderNodeTexWave")
    tex.inputs["Scale"].default_value = (18, 9, 6)[kind]
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*r.uniform(0.05, 0.5, 3), 1)
    ramp.color_ramp.elements[1].color = (*r.uniform(0.5, 1.0, 3), 1)
    out = tex.outputs["Fac"] if "Fac" in tex.outputs else tex.outputs[0]
    nt.links.new(out, ramp.inputs[0]); nt.links.new(ramp.outputs[0], bsdf.inputs["Base Color"])
    return m


def person(tag, seed):
    """Articulated stick-person; returns dict of parts parented to a root empty."""
    root = bpy.data.objects.new(tag, None); scene.collection.objects.link(root)
    parts = {}
    def add(name, prim, loc, mat_kind, **kw):
        getattr(bpy.ops.mesh, prim)(location=loc, **kw)
        o = bpy.context.active_object; o.name = f"{tag}_{name}"; o.parent = root
        o.data.materials.append(textured_mat(o.name, seed * 10 + len(parts), mat_kind))
        bpy.ops.object.shade_smooth(); parts[name] = o
        return o
    add("torso", "primitive_cylinder_add", (0, 0, 1.15), 0, radius=0.18, depth=0.6, vertices=32)
    add("head", "primitive_uv_sphere_add", (0, 0, 1.6), 1, radius=0.12, segments=32, ring_count=16)
    for s in (-1, 1):
        add(f"leg{s}", "primitive_cylinder_add", (0.09 * s, 0, 0.43), 2, radius=0.07, depth=0.86, vertices=24)
        a = add(f"arm{s}", "primitive_cylinder_add", (0.26 * s, 0, 1.15), 1, radius=0.05, depth=0.6, vertices=24)
    return root, parts


A, pa = person("A", 1)
B, pb = person("B", 2)
C, pc = person("C", 3) if BIASED else (None, {})

# frames = sampled states of the motion distribution p(theta)
FRAMES = [
    dict(A=(0.0, 0.0, 0.0), B=None, armA=1.2),           # single subject, centre
    dict(A=(1.0, 0.3, 0.8), B=(-0.6, -0.5, 2.0), armA=0.3),  # subject near edge + 2nd person
    dict(A=(0.3, 0.2, 2.5), B=(0.75, 0.55, 0.4), armA=0.8),  # close pair -> mutual occlusion
]
if len(sys.argv) > sys.argv.index("--") + 2:  # "-- out K seed": K random states drawn from p(theta)
    K, r2 = int(sys.argv[-2]), np.random.default_rng(int(sys.argv[-1]))  # separate rng: cameras stay identical
    disc = lambda: (lambda rad, a: (rad * math.cos(a), rad * math.sin(a)))(math.sqrt(r2.random()), r2.uniform(0, 2 * math.pi))
    if BIASED:  # crowd on one side: centres ~ N((0.7, 0), 0.45^2) clipped to the 1.6 m disc
        def disc():
            while True:
                x, y = r2.normal(0.7, 0.45), r2.normal(0.0, 0.45)
                if x * x + y * y < 1.6 ** 2:
                    return x, y
    FRAMES = []
    while len(FRAMES) < K:
        a, b = disc(), disc(); c = disc() if BIASED else None
        if math.dist(a, b) < 0.45 or (BIASED and (math.dist(a, c) < 0.45 or math.dist(b, c) < 0.45)):
            continue
        FRAMES.append(dict(A=(*a, r2.uniform(0, 2 * math.pi)), armA=r2.uniform(0, 1.4),
                           B=(*b, r2.uniform(0, 2 * math.pi)) if r2.random() < 0.7 else None,
                           C=(*c, r2.uniform(0, 2 * math.pi)) if BIASED and r2.random() < 0.7 else None))


def set_frame(f):
    A.location = (f["A"][0], f["A"][1], 0); A.rotation_euler = (0, 0, f["A"][2])
    for s in (-1, 1):
        pa[f"arm{s}"].rotation_euler = (0, s * f["armA"], 0)
    hide = f["B"] is None
    for o in [B, *pb.values()]:
        o.hide_render = hide; o.hide_viewport = hide
    if not hide:
        B.location = (f["B"][0], f["B"][1], 0); B.rotation_euler = (0, 0, f["B"][2])
    if C is not None:
        hc = f.get("C") is None
        for o in [C, *pc.values()]:
            o.hide_render = hc; o.hide_viewport = hc
        if not hc:
            C.location = (f["C"][0], f["C"][1], 0); C.rotation_euler = (0, 0, f["C"][2])
    bpy.context.view_layer.update()


def look_at_cam(name, pos, target):
    cd = bpy.data.cameras.new(name); cd.angle = math.radians(LENS_DEG)
    c = bpy.data.objects.new(name, cd); scene.collection.objects.link(c)
    c.location = pos
    c.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    return c


LINE = os.environ.get("LINE")
cand = []
for R_ in ([] if LINE else RADII):
    for h in RIG_H:
        for i in range(N_AZ):
            a = 2 * math.pi * i / N_AZ
            cand.append(look_at_cam(f"c{len(cand)}", (R_ * math.cos(a), R_ * math.sin(a), h), (0, 0, 0.9)))
if LINE:
    for h in RIG_H:
        for i in range(N_AZ):
            cand.append(look_at_cam(f"c{len(cand)}", (RIG_R, -4.0 + 8.0 * i / (N_AZ - 1), h), (0, 0, 0.9)))
test = []
for j in range(N_TEST):  # viewer region R: annulus r in [3,4.5], h in [0.8,2.4]
    r, a, h = rng.uniform(3.0, 4.5), rng.uniform(0, 2 * math.pi), rng.uniform(0.8, 2.4)
    if os.environ.get("STAGE"):  # audience only in front: azimuth in [-90, 90] deg
        a = a / 2 - math.pi / 2
    tgt = (rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(0.7, 1.1))
    test.append(look_at_cam(f"t{j}", (r * math.cos(a), r * math.sin(a), h), tgt))
opt = []  # dense viewer samples for the optimiser: 24 azimuths x 2 radii (3.25, 4.25) x alternating heights
if os.environ.get("OPTVIEW"):
    for k in range(48):
        a, r, h = 2 * math.pi * (k % 24) / 24 + (math.pi / 24) * (k // 24), (3.25, 4.25)[k // 24], (1.2, 2.0)[k % 2]
        opt.append(look_at_cam(f"o{k}", (r * math.cos(a), r * math.sin(a), h), (0, 0, 0.9)))
if LINE:  # front 180-degree arc of the 4 m ring, same slots as proxy.FRONT
    for h in RIG_H:
        for i in list(range(18, 24)) + list(range(0, 7)):
            a = 2 * math.pi * i / N_AZ
            opt.append(look_at_cam(f"o{len(opt)}", (RIG_R * math.cos(a), RIG_R * math.sin(a), h), (0, 0, 0.9)))
bpy.context.view_layer.update()

f_px = (RES / 2) / math.tan(math.radians(LENS_DEG) / 2)
K = np.array([[f_px, 0, RES / 2], [0, f_px, RES / 2], [0, 0, 1]], np.float32)
FLIP = np.diag([1, -1, -1, 1]).astype(np.float32)  # blender cam -> opencv cam
c2w = lambda c: np.array(c.matrix_world, np.float32) @ FLIP


def sample_surface(n):
    dg = bpy.context.evaluated_depsgraph_get()
    tris, nrm = [], []
    for o in scene.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        me = o.evaluated_get(dg).to_mesh(); me.calc_loop_triangles()
        M = o.matrix_world
        V = np.array([M @ v.co for v in me.vertices])
        for t in me.loop_triangles:
            tris.append(V[list(t.vertices)])
        o.evaluated_get(dg).to_mesh_clear()
    tris = np.array(tris)
    cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = np.linalg.norm(cr, axis=1)
    idx = rng.choice(len(tris), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    m = u + v > 1; u[m], v[m] = 1 - u[m], 1 - v[m]
    T = tris[idx]
    P = T[:, 0] + u[:, None] * (T[:, 1] - T[:, 0]) + v[:, None] * (T[:, 2] - T[:, 0])
    return P, cr[idx] / area[idx, None]


def visibility(P, N, cams):
    dg = bpy.context.evaluated_depsgraph_get()
    vis = np.zeros((len(P), len(cams)), bool)
    for ci, c in enumerate(cams):
        w2c = np.linalg.inv(c2w(c)); o = np.array(c.location)
        Pc = P @ w2c[:3, :3].T + w2c[:3, 3]
        uv = Pc[:, :2] / Pc[:, 2:3] * f_px + RES / 2
        inf = (Pc[:, 2] > 0) & (uv >= 0).all(1) & (uv < RES).all(1)
        d = o - P
        facing = (d * N).sum(1) > 0
        for pi in np.nonzero(inf & facing)[0]:
            p = Vector(P[pi] + 1e-3 * N[pi]); dv = Vector(o) - p
            hit = scene.ray_cast(dg, p, dv.normalized(), distance=dv.length)[0]
            vis[pi, ci] = not hit
    return vis


for k, f in enumerate(FRAMES):
    set_frame(f)
    d = os.path.join(OUT, f"f{k}")
    for grp, cams in (("cand", cand), ("test", test)):
        for i, c in enumerate(cams):
            scene.camera = c
            scene.render.filepath = os.path.join(d, grp, f"{i:02d}.png")
            bpy.ops.render.render(write_still=True)
    P, N = sample_surface(N_PTS)
    # sanity: flip normals that point inward (cylinders/spheres are closed, outward by default)
    np.savez(os.path.join(d, "meta.npz"), K=K,
             cand_c2w=np.stack([c2w(c) for c in cand]), test_c2w=np.stack([c2w(c) for c in test]),
             pts=P.astype(np.float32), nrm=N.astype(np.float32),
             vis_cand=visibility(P, N, cand), vis_test=visibility(P, N, test),
             **(dict(opt_c2w=np.stack([c2w(c) for c in opt]), vis_opt=visibility(P, N, opt)) if opt else {}))
    print("frame", k, "done")
