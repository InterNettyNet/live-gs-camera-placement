# Does annealing started from the FULL ring discover the front-concentrated layout by itself?
import json
import numpy as np
import proxy
FIT = [f"data3/f{i}" for i in range(8)]
fast = proxy.Fast([dict(np.load(f"{s}/meta.npz")) for s in FIT], proxy.FRONT)
L = json.load(open("layouts_exp3.json"))
front = set(proxy.FRONT)
out = {}
for n in [4, 6, 8, 12]:
    S, J = proxy.anneal(fast, proxy.ring(n))
    out[f"sa360_{n}"] = S
    f = lambda S: sum(c in front for c in S)
    print(f"N={n}: sa(init 360) cvar={J:.3f} front={f(S)}/{n} {S} | used sa cvar={fast.cvar(L[f'sa_{n}']):.3f} front={f(L[f'sa_{n}'])}/{n} "
          f"| ring180 cvar={fast.cvar(L[f'ring180_{n}']):.3f} | ring360 front={f(proxy.ring(n))}/{n}", flush=True)
json.dump(out, open("layouts_sa360.json", "w"))
