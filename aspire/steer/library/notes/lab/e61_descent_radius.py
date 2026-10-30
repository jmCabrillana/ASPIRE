"""E61: capture radius of the descent gate. Near-goal holding chunks of FAILED kb episodes (lever on, E60 setup); the believed eef is
moved toward the memorised place point: eef - alpha * delta (alpha 0 = real state, 1 = virtual frame). Believed distance to the
memorised place point = |eef - alpha*delta - place_ref| (xy). Planned descent in the executed 10 steps vs believed distance."""
import sys, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A, knobs

policy, lab, _ = A.load()
K = knobs.load("transport", 0)
rows = [r for r in json.load(open("outputs/s3/e47.json")) if not r["success"]][::3]
pts = []
for r in rows:
    f = f"outputs/programs/dest_swap_kb/libero_spatial_swap__{r['task']}/episode_{r['ep']}.npz"
    tr = json.load(open(f.replace(".npz", ".json")))
    pl = np.array([x for x in tr["trace"]["log"] if x["key"] == "place"][0]["value"]["delta_cm"]) / 100
    ref = np.load(f"library/references/libero_spatial__{r['task']}.npz")["place"]
    ep = lab.load(f); i = list(ep.data["t"]).index(r["t"]); o = ep.obs(i)
    v = knobs.vector(K, x=pl[0], y=pl[1]).cuda()
    for a in (0, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1):
        ob = dict(o); ob["robot0_eef_pos"] = o["robot0_eef_pos"] - a * np.r_[pl, 0.0]
        dist = np.linalg.norm(ob["robot0_eef_pos"][:2] - ref[:2])
        with lab.edit("expert", 0, lambda x: x + v.to(x.dtype)):
            F = knobs.features(lab.chunk(ob, ep.instruction))
        pts.append((dist, F["z10"] * 100, a))
P = np.array(pts)
print(len(rows), "chunks")
for lo, hi in ((0, .02), (.02, .04), (.04, .06), (.06, .09), (.09, .13), (.13, .2), (.2, .4)):
    m = (P[:, 0] >= lo) & (P[:, 0] < hi)
    if m.any():
        print(f"believed distance to memorised place point {lo * 100:4.0f}-{hi * 100:3.0f} cm: n={m.sum():3d}  planned z in 10 steps "
              f"median {np.median(P[m, 1]):+.1f} cm  P(< -2 cm) {(P[m, 1] < -2).mean():.2f}", flush=True)
