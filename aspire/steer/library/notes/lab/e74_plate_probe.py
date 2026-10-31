"""E74: a PLATE DETECTOR on the policy's own SigLIP patch features (linear probe), to locate the destination in any layout
without task id or template tracking. Labels: plate patches in a few source layouts found by similarity to ONE hand-picked plate
patch (trained spatial 8, raw pixel (192, 73)) + region growing; probe = logistic regression plate vs rest; detection = largest
component of p > 0.5 -> centroid pixel -> table (x, y) via scene.backproject. Evaluated on layouts not used for training."""
import glob, sys, json
sys.path[:0] = ["library", "."]
import numpy as np
from PIL import Image
from scipy import ndimage
from steerlib import scene, analysis
from sklearn.linear_model import LogisticRegression

S = "/tmp/claude-1000/-home-jm-Documents-ASPIRE-aspire-steer/80cbed89-9b42-413e-8ca4-ab510ce240b3/scratchpad"
pol, lab, neu = analysis.load(); vla = pol.policy
def first(name, eps):
    out = []
    for e in eps:
        fs = sorted(glob.glob(f"outputs/programs/*/{name}/episode_{e}.npz"))
        if fs: out.append(np.load(fs[0])["agentview_image"][0])
    return out
F0 = scene.patch_features(vla, first("libero_spatial__8", [0])[0])
seed = F0[73 // 8, 192 // 8]
SRC = ["libero_spatial__0", "libero_spatial__2", "libero_spatial__5", "libero_spatial__7",
       "libero_spatial_swap__2", "libero_spatial_swap__5", "libero_spatial_swap__7"]
X, Y, vis = [], [], []
for name in SRC:
    for im in first(name, [0, 1]):
        F = scene.patch_features(vla, im)
        sim = F @ seed
        r, c = np.unravel_index(np.argmax(sim), sim.shape)
        m = scene.region(F, (c * 8 + 4, r * 8 + 4), tau=0.55, radius=4)
        far = ndimage.binary_dilation(m, iterations=2)
        X.append(F[m]); Y.append(np.ones(m.sum()))
        X.append(F[~far]); Y.append(np.zeros((~far).sum()))
        v = im.copy(); mm = np.kron(m, np.ones((8, 8))).astype(bool); v[mm] = (0.5 * v[mm] + [0, 127, 0]).astype(np.uint8)
        vis.append(v[::-1, ::-1])
        print(name, "seed match at", (c * 8 + 4, r * 8 + 4), "region", m.sum())
Image.fromarray(np.concatenate([np.concatenate(vis[i:i + 7], 1) for i in range(0, 14, 7)], 0)).save(S + "/e74_labels.png")
X = np.concatenate(X); Y = np.concatenate(Y)
clf = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced").fit(X, Y)
print("train acc", clf.score(X, Y), "pos", int(Y.sum()), "neg", int((1 - Y).sum()))
np.save("library/notes/lab/e74_probe.npy", {"w": clf.coef_[0], "b": clf.intercept_[0]}, allow_pickle=True)

def detect(F, thr=0.5):
    p = 1 / (1 + np.exp(-(F @ clf.coef_[0] + clf.intercept_[0])))
    m = p > thr
    labm, n = ndimage.label(m)
    if n == 0: return None, p
    s = ndimage.sum(p, labm, range(1, n + 1)); k = int(np.argmax(s)) + 1
    rr, cc = np.nonzero(labm == k); w = p[rr, cc]
    px = np.array([(cc * 8 + 4) @ w / w.sum(), (rr * 8 + 4) @ w / w.sum()])
    return px, p
TEST = [f"libero_spatial__{t}" for t in range(10)] + [f"libero_spatial_swap__{t}" for t in range(10)]
vis = []; out = {}
for name in TEST:
    res = []
    for k, im in enumerate(first(name, range(2, 8))):
        F = scene.patch_features(vla, im)
        px, p = detect(F)
        xy = None if px is None else scene.backproject(px, 0.90)[:2].round(3).tolist()
        res.append(xy)
        if k == 0:
            v = im.copy(); pm = np.kron(p, np.ones((8, 8))); v = (v * 0.5 + np.stack([0 * pm, pm * 127, 0 * pm], -1)).astype(np.uint8)
            if px is not None: v[int(px[1]) - 3:int(px[1]) + 3, int(px[0]) - 3:int(px[0]) + 3] = [255, 0, 0]
            vis.append(v[::-1, ::-1])
    out[name] = res
    print(f"{name:24s}", res)
Image.fromarray(np.concatenate([np.concatenate(vis[i:i + 5], 1) for i in range(0, 20, 5)], 0)).save(S + "/e74_detect.png")
json.dump(out, open("library/notes/lab/e74_out.json", "w"))
