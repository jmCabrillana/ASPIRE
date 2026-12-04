"""E97: does a relabelled (learned-skill) adapter read the instruction? Predicted 50-step chunks (fixed seed) on observations of
the plan's episodes, frozen vs adapter, under several instructions; distance (cm) of the chunk's endpoint to the frozen VLA's
chunk under the PLAN (= what the adapter was trained to reproduce), mean over chunks."""
import json
import sys
sys.path[:0] = [".", "library"]
import glob
import numpy as np
from steerlib import analysis
from steer import lora
from steer.lab import Lab

pol, lab, _ = analysis.load()
obs_dir, adapter, plan, new = sys.argv[1:5]
others = sys.argv[5:]
eps = [Lab.load(f) for f in sorted(glob.glob(obs_dir + "/episode_*.npz"))[:4]]
items = [(e.obs(i)) for e in eps for i in range(0, len(e), 3)]
def ends(instr):
    return np.array([np.clip(lab.chunk(o, instr, seed=0)[:, :3], -1, 1).sum(0) * 0.95 for o in items])
ref = ends(plan)
res = {"frozen": {}, "adapter": {}}
for k in ["frozen", "adapter"]:
    if k == "adapter":
        meta = json.load(open(adapter + ".json"))
        ad = lora.attach(pol, targets=tuple(meta["targets"]), where=meta["where"], rank=meta["rank"]); lora.load(ad, adapter + ".pt")
    for ins in [plan, new, *others, ""]:
        d = np.linalg.norm(ends(ins) - ref, axis=1)
        res[k][ins or "<empty>"] = (round(float(d.mean()), 1), round(float(np.median(d)), 1))
    if k == "adapter":
        lora.detach(pol, ad)
print(len(items), "chunks; endpoint distance to frozen-under-plan (mean, median cm)")
for k, v in res.items():
    for ins, d in v.items():
        print(f"  {k:8s} {d}  {ins}")
