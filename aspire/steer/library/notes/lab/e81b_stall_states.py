"""E81b: at the STALLED states of the spot-B lever runs (xb_lever, swap 7: holding, hand 5-9 cm short of the goal, lever at -30 cm),
what does the knob still do? Planned 50-step endpoint and executed-10-step motion (x10/y10) for knob x = 0, -0.15, -0.3, -0.45."""
import sys, glob
sys.path[:0] = ['library', '.']
import numpy as np
from steerlib import analysis as A, knobs
from steer.hooks import layers
policy, lab, _ = A.load()
K0 = knobs.load("transport", 0)
G = np.array([-0.165, 0.195])
items = []
for f in sorted(glob.glob("outputs/programs/xb_lever/libero_spatial_swap__7/episode_*.npz")):
    ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]; P = ep.data["robot0_eef_pos"]
    for i in range(len(ep)):
        if 0.0015 < q[i] < 0.03 and 0.03 < np.linalg.norm(P[i, :2] - G) < 0.10 and i > 0 and np.linalg.norm(P[i] - P[i - 1]) < 0.02:
            items.append((ep.obs(i), ep.instruction, P[i]))
items = items[::max(1, len(items) // 12)][:12]
print(len(items), "stalled holding obs; mean eef", np.round(np.mean([p for _, _, p in items], 0), 3))
vec = {"v": None}
h = layers(policy, "expert")[0].mlp.register_forward_hook(lambda m, i, o: None if vec["v"] is None else o + vec["v"].to(o.device, o.dtype))
for d in (0.0, -0.15, -0.3, -0.45, -0.6):
    vec["v"] = knobs.vector(K0, x=d) if d else None
    E, X10, Z = [], [], []
    for o, ins, p in items:
        a = lab.chunk(o, ins); pth = A.path(a)
        E.append((p[:2] + pth[-1][:2])); X10.append(pth[9][:2]); Z.append(pth[-1][2])
    E = np.array(E); X10 = np.array(X10)
    print(f"knob x {d*100:+.0f} cm: planned end {np.round(E.mean(0), 3)} (goal {G}), executed 10-step dx/dy {np.round(X10.mean(0)*100, 1)} cm, planned dz {np.mean(Z)*100:+.1f} cm")
h.remove()
