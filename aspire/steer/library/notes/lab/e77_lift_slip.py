"""E77: WHY does a foreign layout adapter make the bowl slip during the lift (E72)? Frozen-VLA swap-8 episodes (eps 0-9, the
bowl is held in 10/10): at the chunks from the grasp to ~25 steps after it, compare the predicted chunk without / with the swap-2
adapter: early motion of the executed 10 steps (x10, y10, z10 in cm), the 50-step endpoint, the gripper command, speed.
Also the same chunks with the adapter on swap 2's OWN episodes (kb successes) as a reference for what the adapter does there."""
import sys, glob, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steer import lora
from steerlib import analysis as A, knobs
policy, lab, _ = A.load()
meta = json.load(open("library/adapters/kbdistil_swap2_expert.json"))
def chunks_after_grasp(f, n=6):
    ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]
    held = np.nonzero((q > 0.0015) & (q < 0.03))[0]
    if len(held) == 0: return ep, []
    i0 = max(held[0] - 1, 0)
    return ep, list(range(i0, min(i0 + n, len(ep))))
def feats(ep, idx):
    return [knobs.features(lab.chunk(ep.obs(i), ep.instruction)) for i in idx]
ad = None
rows = {}
for name, files in {"swap8_frozen": sorted(glob.glob("outputs/programs/frozen10/libero_spatial_swap__8/episode_*.npz"))[:8],
                    "swap2_kb": sorted(glob.glob("outputs/programs/dest_swap_kb/libero_spatial_swap__2/episode_*.npz"))[:6]}.items():
    out = {"off": [], "on": []}
    for f in files:
        ep, idx = chunks_after_grasp(f)
        if not idx: continue
        off = feats(ep, idx)
        ad = lora.attach(policy, targets=tuple(meta["targets"]), where=meta["where"], rank=meta["rank"]); lora.load(ad, "library/adapters/kbdistil_swap2_expert.pt")
        on = feats(ep, idx)
        lora.detach(policy, ad)
        for k, (a, b) in enumerate(zip(off, on)):
            out["off"].append({**a, "k": k, "q": float(ep.data["robot0_gripper_qpos"][idx[k], 0])}); out["on"].append({**b, "k": k})
    rows[name] = out
    for k in range(6):
        sel = [i for i, r in enumerate(out["off"]) if r["k"] == k]
        def m(key, w): return np.mean([out[w][i][key] for i in sel]) * (100 if key in ("x10", "y10", "z10", "x", "y", "z") else 1)
        print(f"{name} chunk+{k} (n={len(sel)}): " + " | ".join(f"{key} {m(key,'off'):+.1f}->{m(key,'on'):+.1f}" for key in ("x10", "y10", "z10", "z", "grip", "speed")))
