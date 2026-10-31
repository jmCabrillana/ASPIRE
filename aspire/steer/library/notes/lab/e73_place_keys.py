"""E73: task-free PLACE-MEMORY retrieval. Each memory = a known place point (world x, y) + the policy's own SigLIP patch features
of the plate seen there (mean over a 3x3-patch disc at the projected pixel, source first frames). Live: score each memory by the
cosine between the live disc features at its pixel and its key; the best-scoring memory says where the plate is.
Memories: the 10 trained place points (frozen VLA, no intervention) + swap place points A1 (swap 2/4), A2 (swap 0/5/8), B (7/9)
(success end points of development episodes). Keys from a FEW source layouts only; tested on all layouts/episodes."""
import glob, json, sys
import numpy as np
sys.path[:0] = ["library", "."]
from steerlib import scene, analysis

pol, lab, neu = analysis.load()
vla = pol.policy
Z = 0.90
def first(name, eps):
    out = []
    for e in eps:
        fs = sorted(glob.glob(f"outputs/programs/*/{name}/episode_{e}.npz"))
        if fs: out.append(np.load(fs[0])["agentview_image"][0])
    return out

def disc_feat(F, p):
    u = scene.project(np.r_[p[:2], Z]); m = scene.disc_mask(u, 1)
    f = F[m].mean(0); return f / np.linalg.norm(f)

mem = {}
for t in range(10):
    r = np.load(f"library/references/libero_spatial__{t}.npz")
    mem[f"T{t}"] = dict(p=r["place"][:2], src=("libero_spatial__%d" % t, [0, 1]))
mem["A1"] = dict(p=np.array([0.093, 0.076]), src=("libero_spatial_swap__2", [0, 1]))
mem["A2"] = dict(p=np.array([0.076, 0.0]), src=("libero_spatial_swap__5", [0, 1]))
mem["B"] = dict(p=np.array([-0.18, 0.248]), src=("libero_spatial_swap__7", [0, 1]))
Fcache = {}
def feats(img):
    return scene.patch_features(vla, img)
for k, m in mem.items():
    ims = first(m["src"][0], m["src"][1])
    fs = [disc_feat(feats(im), m["p"]) for im in ims]
    f = np.mean(fs, 0); m["key"] = f / np.linalg.norm(f); m["n"] = len(ims)
    print(k, m["p"], "src imgs", len(ims), "pixel", scene.project(np.r_[m["p"], Z]).round(0))

expect = {**{f"libero_spatial__{t}": f"T{t}" for t in range(10)},
          "libero_spatial_swap__2": "A1", "libero_spatial_swap__4": "A1", "libero_spatial_swap__0": "A2",
          "libero_spatial_swap__5": "A2", "libero_spatial_swap__8": "A2", "libero_spatial_swap__7": "B", "libero_spatial_swap__9": "B",
          "libero_spatial_swap__1": "-", "libero_spatial_swap__3": "-", "libero_spatial_swap__6": "-"}
res = {}
for name, ex in expect.items():
    ims = first(name, range(2, 10))
    rows = []
    for im in ims:
        F = feats(im)
        s = {k: float(disc_feat(F, m["p"]) @ m["key"]) for k, m in mem.items()}
        o = sorted(s, key=s.get, reverse=True)
        rows.append((o[0], round(s[o[0]], 3), o[1], round(s[o[1]], 3)))
    ok = sum(r[0] == ex or (ex.startswith("A") and r[0].startswith("A")) for r in rows)
    print(f"{name:26s} expect {ex:3s} n={len(rows)} correct={ok}", rows[:4])
    res[name] = rows
json.dump({k: v for k, v in res.items()}, open("library/notes/lab/e73_out.json", "w"))
np.save("library/notes/lab/e73_keys.npy", {k: dict(p=m["p"], key=m["key"]) for k, m in mem.items()}, allow_pickle=True)
