"""E76: PLATE SEARCH with the place-memory keys: slide each stored plate key (mean SigLIP feature of a 3x3-patch disc at a plate
centre) over every patch position of the live frame; argmax = plate pixel -> table (x, y). Checked against the known plate spots
(T/A/B) and visually on the unknown ones (swap 1, 3, 6)."""
import glob, sys
sys.path[:0] = ["library", "."]
import numpy as np
from PIL import Image
from scipy import ndimage
from steerlib import scene, analysis
S = "/tmp/claude-1000/-home-jm-Documents-ASPIRE-aspire-steer/80cbed89-9b42-413e-8ca4-ab510ce240b3/scratchpad"
pol, lab, neu = analysis.load(); vla = pol.policy
keys = np.load("library/adapters/place_keys.npy", allow_pickle=True).item()
K = np.stack([keys[k]["key"] for k in "TAB"]).mean(0); K /= np.linalg.norm(K)
def first(name, eps):
    out = []
    for e in eps:
        fs = sorted(glob.glob(f"outputs/programs/*/{name}/episode_{e}.npz"))
        if fs: out.append(np.load(fs[0])["agentview_image"][0])
    return out
def search(F, key):
    box = ndimage.uniform_filter(F, size=(3, 3, 1), mode="nearest")      # mean feature of every 3x3 disc
    box /= np.linalg.norm(box, axis=-1, keepdims=True)
    s = box @ key
    s[:6] = -1                                                             # rows above the table (robot/wall)
    r, c = np.unravel_index(np.argmax(s), s.shape)
    return np.array([c * 8 + 4, r * 8 + 4]), s
TRUE = {"T": (195, 72), "A": (133, 70), "B": (185, 128)}
EXP = {**{f"libero_spatial__{t}": "T" for t in range(10)}, **{f"libero_spatial_swap__{t}": e for t, e in
       {0: "A", 2: "A", 4: "A", 5: "A", 8: "A", 7: "B", 9: "B", 1: "?", 3: "?", 6: "?"}.items()}}
vis = []
for name, ex in EXP.items():
    errs = []
    for i, im in enumerate(first(name, range(2, 6))):
        F = scene.patch_features(vla, im)
        px, s = search(F, K)
        if ex != "?": errs.append(round(float(np.linalg.norm(px - np.array(TRUE[ex]))), 0))
        else: errs.append(tuple(px))
        if i == 0 and (ex == "?" or name.endswith("8")):
            v = im.copy(); v[int(px[1]) - 4:int(px[1]) + 4, int(px[0]) - 4:int(px[0]) + 4] = [0, 255, 0]; vis.append(v[::-1, ::-1])
    print(f"{name:24s} {ex} px-errors/pixels:", errs)
Image.fromarray(np.concatenate(vis, 1)).save(S + "/e76.png")
