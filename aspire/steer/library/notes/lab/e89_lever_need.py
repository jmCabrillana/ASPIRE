"""E89: a runtime signal for WHEN the found-plate lever is needed. place_bank5 recordings (swap 8: memory lands; swap 0: memory
overshoots), holding chunks after the memory is on (held >= 25 steps, before the descent): the swap-2 memory's planned 50-step end
point (adapter attached, no lever) vs the found plate goal (plate search on the episode's first frame). Distance distribution per
layout and per outcome."""
import sys, glob, json
sys.path[:0] = ['library', '.']
import numpy as np
from steer import lora
from steerlib import analysis as A, scene, placemem
policy, lab, _ = A.load(); vla = policy.policy
keys = np.load("library/adapters/place_keys.npy", allow_pickle=True).item()
meta = json.load(open("library/adapters/kbdistil_swap2_expert.json"))
ad = lora.attach(policy, targets=tuple(meta["targets"]), where=meta["where"], rank=meta["rank"]); lora.load(ad, "library/adapters/kbdistil_swap2_expert.pt")
for t in (8, 0):
    rows = []
    for f in sorted(glob.glob(f"outputs/programs/place_bank5/libero_spatial_swap__{t}/episode_*.npz"))[:14]:
        ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]; P = ep.data["robot0_eef_pos"]
        goal = placemem.goal_xy(placemem.plate_search(scene.patch_features(vla, ep.data["agentview_image"][0]), keys)[0])
        h = np.nonzero((q > 0.0015) & (q < 0.03))[0]
        if len(h) < 5: continue
        idx = [i for i in h[3:7] if i < len(ep)]
        ends = [P[i, :2] + A.path(lab.chunk(ep.obs(i), ep.instruction))[-1][:2] for i in idx]
        d = [float(np.linalg.norm(e - goal)) for e in ends]
        rows.append((ep.success, round(min(d) * 100, 1), round(float(np.median(d)) * 100, 1)))
    print(f"swap {t}:", sorted(rows), flush=True)
lora.detach(policy, ad)
