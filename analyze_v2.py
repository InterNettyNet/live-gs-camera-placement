# Which rule layout would each training-free score pick? Scores are computed on the FIT states only (no evaluation
# images). Writes analysis_v2.json, read by paper2/make_tables.py.
import json
import numpy as np
import proxy2

out = {"exp4": {}, "exp5": {}}
for D in ("data6", "data7"):
    L = json.load(open(f"layouts_exp4_{D}.json"))
    ms = [dict(np.load(f"{D}/f{i}/meta.npz")) for i in range(8)]
    sc = {"Q": proxy2.Fast(ms, "opt"), "Q_res": proxy2.Fast(ms, "opt", res=True)}
    for n in (4, 6, 8):
        rings = [f"ring_r{i}" for i in range(3)]
        out["exp4"][f"{D}_{n}"] = {k: max(rings, key=lambda r: f.cvar(L[f"{r}_{n}"])) for k, f in sc.items()}
L = json.load(open("layouts_exp5.json"))
f = proxy2.Fast([dict(np.load(f"data_panoptic/f{i}/meta.npz")) for i in range(4)], "opt")
for n in (4, 6, 8, 12):
    out["exp5"][str(n)] = {"Q": max(("ring", "ringb", "spread"), key=lambda r: f.cvar(L[f"{r}_{n}"]))}
json.dump(out, open("analysis_v2.json", "w"), indent=1)
print(json.dumps(out))
