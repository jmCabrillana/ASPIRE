"""E82: spatial_swap 1 (pick bowl not moved, plate and another bowl exchanged): the frozen VLA's reach stops ~8 cm short and grasps
air. Planned 50-step endpoint (eef + path) of every chunk before the grasp, trained layout vs swap (frozen10 recordings)."""
import sys, glob
sys.path[:0] = ['library', '.']
import numpy as np
from steerlib import analysis as A
policy, lab, _ = A.load()
for name in ["libero_spatial__1", "libero_spatial_swap__1"]:
    for f in sorted(glob.glob(f"outputs/programs/frozen10/{name}/episode_*.npz"))[:4]:
        ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]; P = ep.data["robot0_eef_pos"]
        ig = int(np.argmax(q < 0.035))
        ends = []
        for i in range(0, min(ig + 1, len(ep))):
            a = lab.chunk(ep.obs(i), ep.instruction); pth = A.path(a)
            k = int(np.argmin(pth[:, 2])); ends.append(np.round((P[i] + pth[k])[:2], 3).tolist())
        print(name, f[-6:-4], "close at", np.round(P[ig, :2], 3).tolist(), "planned grasp pts (lowest point of each plan)", ends)
