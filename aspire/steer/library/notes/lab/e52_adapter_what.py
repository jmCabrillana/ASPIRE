"""E52: what did the self-distilled swap adapter (kbdistil_swap2_expert) learn? Holding chunks (z > 1.0) of:
 SWAP     = kb episodes on spatial_swap 2 (plate moved ~ -15.6 cm y),
 TRAINED  = frozen VLA on trained spatial 2 (rec10, plate at its trained spot),
 SWAP+TI  = swap observations with BOTH images replaced by trained-layout images of a holding chunk (state kept),
 TRAINED+SI = trained observations with swap images.
Endpoint (xy, cm) shift caused by the adapter. If the shift is image-driven it should follow the images; if it is a memorised
offset it appears whatever the images."""
import sys, glob, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A
from steer import lora

policy, lab, _ = A.load()


def hold(files, n=12):
    out = []
    for f in files:
        ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]
        out += [(ep.obs(i), ep.instruction) for i in range(len(ep)) if 0.0005 < q[i] < 0.03 and ep.data["robot0_eef_pos"][i, 2] > 1.0]
    return out[:: max(1, len(out) // n)][:n]


SW = hold([f"outputs/programs/dest_swap_kb/libero_spatial_swap__2/episode_{e}.npz" for e in range(10, 20)])
TR = hold(sorted(glob.glob("outputs/programs/rec10/libero_spatial__2/episode_*.npz")))
n = min(len(SW), len(TR)); SW, TR = SW[:n], TR[:n]


def mix(a, b):  # state etc. from a, images from b
    o = dict(a[0]); o["agentview_image"] = b[0]["agentview_image"]; o["robot0_eye_in_hand_image"] = b[0]["robot0_eye_in_hand_image"]
    return (o, a[1])


sets = {"SWAP": SW, "TRAINED": TR, "SWAP state + TRAINED images": [mix(a, b) for a, b in zip(SW, TR)],
        "TRAINED state + SWAP images": [mix(b, a) for a, b in zip(SW, TR)],
        "SWAP, other instruction (spatial 5)": [(o, "pick up the black bowl on the ramekin and place it on the plate") for o, _ in SW]}
base = {k: [A.path(lab.chunk(o, i))[-1, :2] for o, i in v] for k, v in sets.items()}
meta = json.load(open("library/adapters/kbdistil_swap2_expert.json"))
ad = lora.attach(policy, targets=tuple(meta["targets"]), where=meta["where"], rank=meta["rank"])
lora.load(ad, "library/adapters/kbdistil_swap2_expert.pt")
for k, v in sets.items():
    sh = np.array([A.path(lab.chunk(o, i))[-1, :2] - b for (o, i), b in zip(v, base[k])]) * 100
    print(f"{k:38s} n={len(v)} adapter shift of the endpoint (cm): median x {np.median(sh[:, 0]):+.1f} y {np.median(sh[:, 1]):+.1f}  "
          f"|shift| {np.median(np.linalg.norm(sh, axis=1)):.1f}", flush=True)
lora.detach(policy, ad)
