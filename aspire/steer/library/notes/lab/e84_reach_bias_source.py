"""E84: source of the reach bias on spatial_swap 1 (E82: the VLA closes on air ~8 cm short of a bowl that did not move).
Pre-grasp chunks of frozen10 swap-1 episodes; planned grasp point (lowest point of the 50-step plan) with (a) the real images,
(b) the agentview image replaced by the TRAINED layout's frame at the same chunk index, (c) the wrist image replaced likewise,
(d) both. Same instruction, same proprio state. Trained-layout frames from frozen10 libero_spatial 1 recordings."""
import sys, glob
sys.path[:0] = ['library', '.']
import numpy as np
from steerlib import analysis as A
policy, lab, _ = A.load()
tr = [lab.load(f) for f in sorted(glob.glob("outputs/programs/frozen10/libero_spatial__1/episode_*.npz"))[:4]]
res = {k: [] for k in "abcd"}
for f in sorted(glob.glob("outputs/programs/frozen10/libero_spatial_swap__1/episode_*.npz"))[:4]:
    ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]; P = ep.data["robot0_eef_pos"]
    ig = int(np.argmax(q < 0.035))
    T = tr[len(res["a"]) % len(tr)]
    for i in range(int(__import__("os").environ.get("I0", "0")), int(__import__("os").environ.get("I1", "3"))):
        o = ep.obs(i); j = min(i, len(T) - 1); ot = T.obs(j)
        for k, (av, wr) in {"a": (0, 0), "b": (1, 0), "c": (0, 1), "d": (1, 1)}.items():
            oo = dict(o)
            if av: oo["agentview_image"] = ot["agentview_image"]
            if wr: oo["robot0_eye_in_hand_image"] = ot["robot0_eye_in_hand_image"]
            pth = A.path(lab.chunk(oo, ep.instruction)); m = int(np.argmin(pth[:, 2]))
            res[k].append((P[i] + pth[m])[:2])
for k, name in zip("abcd", ["real images", "trained agentview", "trained wrist", "both trained"]):
    v = np.array(res[k]); print(f"{name:18s} planned grasp x,y mean {np.round(v.mean(0), 3)}  (trained-layout grasp ~(-0.188, 0.362))")
