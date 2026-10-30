"""E66: does the self-distilled adapter (kbdistil_swap2) act at the end of denoising like the knobs (E63) and the instruction (E64)?
Its LoRA is switched on only at a subset of the 10 flow steps (B zeroed otherwise; switched by a pre-hook on the first LoRA slot,
expert layer 0 q_proj, the first adapted module of every flow step). Fraction of the full adapter's endpoint shift, holding chunks
of unseen kb episodes 10-19 on spatial_swap 2."""
import sys
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A
from steer import lora

policy, lab, _ = A.load()
items = []
for e in range(10, 20):
    ep = lab.load(f"outputs/programs/dest_swap_kb/libero_spatial_swap__2/episode_{e}.npz"); q = ep.data["robot0_gripper_qpos"][:, 0]
    items += [(ep.obs(i), ep.instruction) for i in range(len(ep)) if 0.0005 < q[i] < 0.03 and ep.data["robot0_eef_pos"][i, 2] > 1.0][::3]
items = items[:12]
base = [A.path(lab.chunk(o, i))[-1, :2] for o, i in items]
ad = lora.attach(policy, targets=("q_proj", "v_proj"), where="expert", rank=8)
lora.load(ad, "library/adapters/kbdistil_swap2_expert.pt")
B0 = [m.B.data.clone() for _, _, m in ad.slots]
state = {"i": -1, "S": set(range(10))}


def pre(mod, inp):
    state["i"] += 1
    on = state["i"] in state["S"]
    for j, (_, _, m) in enumerate(ad.slots):
        m.B.data.copy_(B0[j] if on else torch.zeros_like(B0[j]))


h = ad.slots[0][2].register_forward_pre_hook(pre)


def shift(S):
    state["S"] = S
    out = []
    for (o, ins), b in zip(items, base):
        state["i"] = -1
        out.append(A.path(lab.chunk(o, ins))[-1, :2] - b)
    return np.array(out)


ref = shift(set(range(10))).mean(0)
print("calls per chunk check:", state["i"] + 1, "| full shift (cm)", np.round(ref * 100, 1), flush=True)
frac = lambda s: float(s.mean(0) @ ref / (ref @ ref))
subs = {"first 5": set(range(5)), "last 5": set(range(5, 10)), "last 3": {7, 8, 9}, "last 1": {9}}
subs.update({f"step {i}": {i} for i in range(10)})
print(" | ".join(f"{k}: {frac(shift(S)):.2f}" for k, S in subs.items()))
h.remove(); lora.detach(policy, ad)
