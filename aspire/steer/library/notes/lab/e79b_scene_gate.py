"""E79b: scene gate for the place bank: max cosine of the first-frame VLM-L2 agentview key to ANY stored spatial layout key
(bank_keys.pt: trained 2/4/5, swap 2/4/5) on spatial layouts (all 10 swaps, trained) vs goal-suite scenes."""
import sys, glob
sys.path[:0] = ['library', '.']
import torch, numpy as np
from steerlib import analysis as A
policy, lab, _ = A.load()
keys = torch.load("library/adapters/bank_keys.pt")
res = {}
for d in sorted(glob.glob("outputs/programs/*/libero_goal*__*") + glob.glob("outputs/programs/*/libero_spatial*__*")):
    name = d.split("/")[-1]
    if res.get(name, [None])[0] is not None and len(res[name]) >= 2: continue
    for f in sorted(glob.glob(d + "/episode_*.npz"))[:2]:
        ep = lab.load(f)
        k = lab.capture(ep.obs(0), ep.instruction, "vlm", [2])[2][0:64].flatten(); k = k / k.norm()
        m = max(float(k @ v["key"].to(k.device) / v["key"].norm()) for v in keys.values())
        res.setdefault(name, []).append(round(m, 3))
for name in sorted(res): print(name, res[name])
g = [x for n, v in res.items() if "goal" in n for x in v]; s = [x for n, v in res.items() if "spatial" in n for x in v]
print("goal max", max(g), "spatial min", min(s))
