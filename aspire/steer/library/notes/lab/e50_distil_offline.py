"""E50 (offline): does an adapter distilled from the internal controller's own successes (dest_swap_kb, spatial_swap 2) move the
VLA's predicted place point by itself? On holding chunks of UNSEEN kb episodes 10-19 (lever off in the lab), endpoint of the
predicted chunk: frozen, frozen + lever (P8 @ tracked delta), adapter, adapter + lever. Fraction of the lever's shift that the
adapter reproduces = <adapter shift, lever shift> / |lever shift|^2. Also on spatial_swap 4/5 holding chunks (transfer)."""
import sys, glob, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A
from steer import lora

policy, lab, _ = A.load()
P8 = torch.load("library/directions/knobs_transport_L0.pt")["P"].cuda()


def holding(files):
    out = []
    for f in files:
        ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]
        tr = json.load(open(f.replace(".npz", ".json")))
        d = [x for x in tr["trace"]["log"] if x["key"] == "place"][0]["value"]["delta_cm"]
        for i in range(len(ep)):
            if 0.0005 < q[i] < 0.03 and ep.data["robot0_eef_pos"][i, 2] > 1.0:
                out.append((ep.obs(i), ep.instruction, np.array(d) / 100))
    return out


def endp(o, ins, v=None):
    if v is None:
        return A.path(lab.chunk(o, ins))[-1, :2]
    with lab.edit("expert", 0, lambda x: x + v.to(x.dtype)):
        return A.path(lab.chunk(o, ins))[-1, :2]


sets = {"swap2 eps10-19": holding([f"outputs/programs/dest_swap_kb/libero_spatial_swap__2/episode_{e}.npz" for e in range(10, 20)])[::2],
        "swap4": holding(sorted(glob.glob("outputs/programs/dest_swap_kb/libero_spatial_swap__4/episode_*.npz")))[::2],
        "swap5": holding(sorted(glob.glob("outputs/programs/dest_swap_kb/libero_spatial_swap__5/episode_*.npz")))[::2]}
base = {k: [(endp(o, i), endp(o, i, P8 @ torch.tensor([d[0], d[1], 0, 0, 0, 0, 0, 0], device="cuda", dtype=torch.float32)))
            for o, i, d in v] for k, v in sets.items()}
for name in ("kbdistil_swap2_expert", "kbdistil_swap2_expert600", "kbdistil_swap2_both"):
    meta = json.load(open(f"library/adapters/{name}.json"))
    sites = ["vlm", "expert"] if meta["where"] == "both" else [meta["where"]]
    ads = [lora.attach(policy, targets=tuple(meta["targets"]), where=w, rank=meta["rank"]) for w in sites]
    lora.load(lora.Adapter(slots=[s for a in ads for s in a.slots]), f"library/adapters/{name}.pt")
    try:
        for k, v in sets.items():
            fr, both = [], []
            for (o, i, d), (e0, eL) in zip(v, base[k]):
                eA = endp(o, i)
                eAL = endp(o, i, P8 @ torch.tensor([d[0], d[1], 0, 0, 0, 0, 0, 0], device="cuda", dtype=torch.float32))
                s = eL - e0
                fr.append(float((eA - e0) @ s / (s @ s)) if s @ s > 1e-6 else np.nan)
                both.append(float((eAL - e0) @ s / (s @ s)) if s @ s > 1e-6 else np.nan)
            print(f"{name:26s} {k:15s} n={len(v)}: adapter alone reproduces {np.nanmedian(fr):.2f} of the lever shift "
                  f"(IQR {np.nanpercentile(fr, 25):.2f}-{np.nanpercentile(fr, 75):.2f}); adapter + lever {np.nanmedian(both):.2f}", flush=True)
    finally:
        for a in ads:
            lora.detach(policy, a)
