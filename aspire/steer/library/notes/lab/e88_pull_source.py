"""E88: what anchors the near-term pull back toward the memorised place point (E81b)? At the stalled spot-B states (xb_lever
swap 7, hand 3-10 cm short of the goal), executed-10-step motion (x10, y10) and planned dz with the endpoint knob at -30 cm:
(a) real inputs, (b) proprio eef position shifted so the policy believes it is AT its memorised place point (trained spatial 7
reference place), (c) shifted halfway, (d) agentview replaced by the trained layout 7 frame at the hold phase."""
import sys, glob
sys.path[:0] = ['library', '.']
import numpy as np
from steerlib import analysis as A, knobs
from steer.hooks import layers
policy, lab, _ = A.load()
K0 = knobs.load("transport", 0)
G = np.array([-0.165, 0.195])
ref = np.load("library/references/libero_spatial__7.npz")["place"]
trf = np.load("library/references/reach_frames.npz")["libero_spatial__7"]
items = []
for f in sorted(glob.glob("outputs/programs/xb_lever/libero_spatial_swap__7/episode_*.npz")):
    ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]; P = ep.data["robot0_eef_pos"]
    for i in range(1, len(ep)):
        if 0.0015 < q[i] < 0.03 and 0.03 < np.linalg.norm(P[i, :2] - G) < 0.10 and np.linalg.norm(P[i] - P[i - 1]) < 0.02:
            items.append((ep.obs(i), ep.instruction, P[i]))
items = items[::max(1, len(items) // 12)][:12]
print(len(items), "stalled obs; mean eef", np.round(np.mean([p for _, _, p in items], 0), 3), "memorised place", np.round(ref, 3))
vec = {"v": knobs.vector(K0, x=-0.3)}
h = layers(policy, "expert")[0].mlp.register_forward_hook(lambda m, i, o: o + vec["v"].to(o.device, o.dtype))
def run(mod):
    X, Z = [], []
    for o, ins, p in items:
        oo = mod(dict(o), p); pth = A.path(lab.chunk(oo, ins)); X.append(pth[9][:2]); Z.append(pth[-1][2])
    return np.mean(X, 0) * 100, np.mean(Z) * 100
def shift(frac):
    def m(o, p):
        e = np.array(o["robot0_eef_pos"], dtype=np.float32).copy(); e[:2] = e[:2] + frac * (ref[:2] - p[:2]); o["robot0_eef_pos"] = e; return o
    return m
for name, mod in [("real", lambda o, p: o), ("proprio AT memorised place", shift(1.0)), ("proprio halfway", shift(0.5)),
                  ("trained agentview (late frame)", lambda o, p: {**o, "agentview_image": trf[-1]})]:
    x10, dz = run(mod); print(f"{name:32s}: executed 10-step dx,dy {np.round(x10, 1)} cm, planned dz {dz:+.1f} cm")
h.remove()
