"""E80: does the frozen VLA's own plan right after the lift predict where it will place (its memorised place point, which encodes
the bowl-in-hand offset relative to the memorised plate)? frozen10 recordings (10-step re-planning), swap 8 + trained spatial
tasks: predicted 50-step endpoint (eef + path) at chunks +1..+5 after the grasp vs the hand position at release."""
import sys, glob
sys.path[:0] = ['library', '.']
import numpy as np
from steerlib import analysis as A
policy, lab, _ = A.load()
for name in sys.argv[1:]:
    for f in sorted(glob.glob(f"outputs/programs/frozen10/{name}/episode_*.npz"))[:6]:
        ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]; P = ep.data["robot0_eef_pos"]
        held = np.nonzero((q > 0.0015) & (q < 0.03))[0]
        if len(held) == 0: continue
        i0 = held[0]; rel = i0 + int(np.argmax(~((q[i0:] > 0.0015) & (q[i0:] < 0.03)))) if (~((q[i0:] > 0.0015) & (q[i0:] < 0.03))).any() else len(q) - 1
        ends = []
        for k in range(1, 6):
            i = i0 + k
            if i >= len(ep): break
            a = lab.chunk(ep.obs(i), ep.instruction)
            ends.append(np.round((P[i] + A.path(a)[-1])[:2], 3).tolist())
        print(name, f[-6:-4], "success", ep.success, "release/end", np.round(P[rel][:2], 3).tolist(), "planned ends", ends)
