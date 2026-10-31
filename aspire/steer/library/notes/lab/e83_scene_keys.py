"""E83: scene-gate keys v3 = first-frame VLM-L2 agentview keys (64 x 960 un-pooled) of every spatial layout seen in development
(trained spatial 0-9 and swaps 0, 2, 4, 5, 7, 8, 9; eps 0-4 each, any program's recordings) -> library/adapters/scene_keys.pt.
Gate statistic = max cosine to any key: leave-one-layout-out for the spatial layouts vs all goal-suite scenes."""
import sys, glob
sys.path[:0] = ['library', '.']
import torch
from steerlib import analysis as A
policy, lab, _ = A.load()
def key(f):
    ep = lab.load(f); k = lab.capture(ep.obs(0), ep.instruction, "vlm", [2])[2][0:64].flatten(); return k / k.norm()
names = [f"libero_spatial__{t}" for t in range(10)] + [f"libero_spatial_swap__{t}" for t in (0, 2, 4, 5, 7, 8, 9)]
keys = {}
for n in names:
    fs = []
    for e in range(5):
        g = sorted(glob.glob(f"outputs/programs/*/{n}/episode_{e}.npz"))
        if g: fs.append(g[0])
    ks = torch.stack([key(f) for f in fs]); keys[n] = ks.mean(0)
    print(n, len(fs), flush=True)
torch.save(keys, "library/adapters/scene_keys.pt")
def gate(k, exclude=None):
    return max(float(k @ v / v.norm()) for n, v in keys.items() if n != exclude)
for d in sorted(set(glob.glob("outputs/programs/*/libero_goal*__*"))):
    fs = sorted(glob.glob(d + "/episode_*.npz"))[:1]
    for f in fs: print("GOAL", d.split("/")[-1], round(gate(key(f)), 3))
for n in names + ["libero_spatial_swap__1", "libero_spatial_swap__3", "libero_spatial_swap__6"]:
    g = sorted(glob.glob(f"outputs/programs/*/{n}/episode_1[0-4].npz"))[:2]
    for f in g: print("SPAT-LOO", n, round(gate(key(f), exclude=n), 3), "in", round(gate(key(f)), 3))
