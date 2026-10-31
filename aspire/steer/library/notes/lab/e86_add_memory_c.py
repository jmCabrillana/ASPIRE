"""E86: grow the place-memory store by one spot learned from use: C = the plate spot of spatial_swap 1 (pixel from the plate search on
its first frames, E76), key = mean SigLIP disc feature there (eps 0-1), goal = mean gripper end point of the 2 successes of
pick_place.py. Check: plate scores (T/A/B/C) on all layouts, eps 2-5 (C must win only on swap 1). Writes place_keys_v2.npy."""
import glob, sys
sys.path[:0] = ["library", "."]
import numpy as np
from steerlib import scene, analysis, placemem
pol, lab, neu = analysis.load(); vla = pol.policy
keys = np.load("library/adapters/place_keys.npy", allow_pickle=True).item()
def first(name, eps):
    out = []
    for e in eps:
        fs = sorted(glob.glob(f"outputs/programs/*/{name}/episode_{e}.npz"))
        if fs: out.append(np.load(fs[0])["agentview_image"][0])
    return out
pxs = [placemem.plate_search(scene.patch_features(vla, im), keys)[0] for im in first("libero_spatial_swap__1", range(6))]
px = np.median(np.array(pxs), 0); print("swap 1 plate pixels", [p.tolist() for p in pxs], "->", px)
ks = []
for im in first("libero_spatial_swap__1", [0, 1]):
    F = scene.patch_features(vla, im); f = F[scene.disc_mask(px, 1)].mean(0); ks.append(f / np.linalg.norm(f))
k = np.mean(ks, 0); k /= np.linalg.norm(k)
ends = [np.load(f)["robot0_eef_pos"][-1][:2] for f in ["outputs/programs/pick_place/libero_spatial_swap__1/episode_12.npz", "outputs/programs/pick_place/libero_spatial_swap__1/episode_8.npz"]]
keys2 = dict(keys); keys2["C"] = {"px": tuple(int(x) for x in px), "key": k, "goal": np.mean(ends, 0), "goal_src": "2 successes of pick_place on swap 1"}
print("C goal", keys2["C"]["goal"])
for n in [f"libero_spatial__{t}" for t in range(10)] + [f"libero_spatial_swap__{t}" for t in range(10)]:
    rows = []
    for im in first(n, range(2, 6)):
        sc = placemem.plate_scores(scene.patch_features(vla, im), keys2); b = max(sc, key=sc.get)
        rows.append(f"{b}:{sc[b]:.2f}/C{sc['C']:.2f}")
    print(n, rows)
np.save("library/adapters/place_keys_v2.npy", keys2, allow_pickle=True)
# --- contrastive key: subtract the background feature at the pixel (mean over trained layouts, eps 0-1)
bgs = []
for t in range(10):
    for im in first(f"libero_spatial__{t}", [0, 1]):
        F = scene.patch_features(vla, im); f = F[scene.disc_mask(px, 1)].mean(0); bgs.append(f / np.linalg.norm(f))
bg = np.mean(bgs, 0)
kc = k - bg; kc /= np.linalg.norm(kc)
def cscore(F):
    f = F[scene.disc_mask(px, 1)].mean(0); f = f / np.linalg.norm(f) - bg; return float(f @ kc / np.linalg.norm(f))
print("CONTRASTIVE C scores")
for n in [f"libero_spatial__{t}" for t in range(10)] + [f"libero_spatial_swap__{t}" for t in range(10)]:
    print("CC", n, [round(cscore(scene.patch_features(vla, im)), 2) for im in first(n, range(2, 6))])
keys2["C"].update(bg=bg, key_c=kc)
np.save("library/adapters/place_keys_v2.npy", keys2, allow_pickle=True)
