# Smallest checks of planner.py: run with `python test_planner.py`.
import numpy as np
import planner

v = planner.Venue(arc=180)
assert len(v.cams) == 48 and all(v.in_arc(v.cams[i]) for i in v.front)
assert len(planner.ring(v, 8)) == 8 and len(planner.arc_ring(v, 7)) == 7
assert all(v.in_arc(v.cams[i]) for i in planner.arc_ring(v, 7))
m = v.metas(n_states=2)[0]
assert m["vis_cand"].shape == (v.n_pts, 48) and m["vis_cand"].any() and not m["vis_cand"].all()
f = planner.ViewerFast(v.metas(n_states=2))
assert f.views(planner.arc_ring(v, 8)).mean() > f.views(planner.arc_ring(v, 3)).mean()  # more cameras, higher Q
b = {"arc_ring": dict(n=9, layout="arc_ring"), "optimized": dict(n=8, layout="optimized"), "ring360": None}
assert planner.recommend(b, "pred_mean")["layout"] == "arc_ring"
b["optimized"]["n"] = 7
assert planner.recommend(b, "pred_mean")["layout"] == "optimized"
print("planner checks ok")
