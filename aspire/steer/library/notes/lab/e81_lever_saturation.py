"""E81: WHERE does the destination lever saturate? Holding chunks of frozen10 recordings (swap 8 + trained spatial 2; chunks +2..+5
after the grasp). Sweep the E42 x and y knob doses (expert L0, all flow steps) from 0 to +-40 cm and measure the predicted 50-step
endpoint shift (offline, fixed noise). Then the same with the knob split over layers 0 + 4 + 8 (knobs_transport_L4/L8 if present)."""
import sys, glob
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A, knobs
from steer.hooks import layers
policy, lab, _ = A.load()
K0 = knobs.load("transport", 0)
items = []
for name in ["libero_spatial_swap__8", "libero_spatial__2"]:
    for f in sorted(glob.glob(f"outputs/programs/frozen10/{name}/episode_*.npz"))[:4]:
        ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]
        held = np.nonzero((q > 0.0015) & (q < 0.03))[0]
        for k in (2, 4):
            if len(held) and held[0] + k < len(ep): items.append((ep.obs(held[0] + k), ep.instruction))
print(len(items), "holding obs")
vec = {"v": None}
h = layers(policy, "expert")[0].mlp.register_forward_hook(lambda m, i, o: None if vec["v"] is None else o + vec["v"].to(o.device, o.dtype))
def ends():
    return np.array([A.path(lab.chunk(o, ins))[-1][:2] for o, ins in items])
vec["v"] = None; base = ends()
for axis in ("x", "y"):
    row = []
    for d in (0.05, 0.1, 0.2, 0.3, 0.4, -0.1, -0.2, -0.3, -0.4):
        vec["v"] = knobs.vector(K0, **{axis: d}); e = ends() - base
        j = 0 if axis == "x" else 1
        row.append(f"{d*100:+.0f}->{np.mean(e[:, j])*100:+.1f}({np.mean(e[:, 1-j])*100:+.1f})")
    print(axis, " ".join(row))
h.remove()
