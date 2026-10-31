"""E73b: place-memory retrieval with memories defined by the plate's PIXEL (read off development frames) instead of the gripper's
success end point: T = trained layouts (raw (195, 72)), A = swap 2/5 plate (133, 70), B = swap 7 plate (185, 128).
Key = mean SigLIP patch feature (policy's own vision tower) in a disc at that pixel, from 2 source frames each
(trained 0 + 2, swap 2 + 5, swap 7). Score = cosine live-disc vs key; retrieval = argmax. Tested on all layouts, eps 2-7."""
import glob, sys, json, os
sys.path[:0] = ["library", "."]
import numpy as np
from steerlib import scene, analysis
pol, lab, neu = analysis.load(); vla = pol.policy
R = int(os.environ.get("R", "1"))
def first(name, eps):
    out = []
    for e in eps:
        fs = sorted(glob.glob(f"outputs/programs/*/{name}/episode_{e}.npz"))
        if fs: out.append(np.load(fs[0])["agentview_image"][0])
    return out
def disc(F, px):
    f = F[scene.disc_mask(px, R)].mean(0); return f / np.linalg.norm(f)
MEM = {"T": ((195, 72), [("libero_spatial__0", 0), ("libero_spatial__2", 0), ("libero_spatial__5", 0)]),
       "A": ((133, 70), [("libero_spatial_swap__2", 0), ("libero_spatial_swap__5", 0)]),
       "B": ((185, 128), [("libero_spatial_swap__7", 0), ("libero_spatial_swap__7", 1)])}
keys = {}
for k, (px, src) in MEM.items():
    fs = [disc(scene.patch_features(vla, first(n, [e])[0]), px) for n, e in src]
    f = np.mean(fs, 0); keys[k] = f / np.linalg.norm(f)
EXP = {**{f"libero_spatial__{t}": "T" for t in range(10)}, **{f"libero_spatial_swap__{t}": e for t, e in
       {0: "A", 2: "A", 4: "A", 5: "A", 8: "A", 7: "B", 9: "B", 1: "-", 3: "-", 6: "-"}.items()}}
tot = {}
for name, ex in EXP.items():
    rows = []
    for im in first(name, range(2, 8)):
        F = scene.patch_features(vla, im)
        s = {k: float(disc(F, MEM[k][0]) @ keys[k]) for k in keys}
        o = sorted(s, key=s.get, reverse=True); rows.append((o[0], round(s[o[0]] - s[o[1]], 3), {k: round(v, 2) for k, v in s.items()}))
    ok = sum(r[0] == ex for r in rows); tot[ex] = [tot.get(ex, [0, 0])[0] + ok, tot.get(ex, [0, 0])[1] + len(rows)]
    print(f"{name:24s} {ex} {ok}/{len(rows)}", [(r[0], r[1]) for r in rows], rows[0][2])
print("R", R, tot)
np.save(f"library/notes/lab/e73b_keys_R{R}.npy", {k: dict(px=MEM[k][0], key=keys[k]) for k in keys}, allow_pickle=True)
