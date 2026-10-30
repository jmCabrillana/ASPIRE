"""E62: where inside the action expert does the self-distilled adapter (kbdistil_swap2_expert, LoRA on q/v of all 16 expert
layers) write the new destination? On holding chunks of unseen kb episodes 10-19 (spatial_swap 2): endpoint shift of the full
adapter (reference), of the adapter kept in ONE layer only, and with ONE layer removed. Odd expert layers cross-attend to the
prefix (the instruction/destination is read there: E23 'stove' at L11/L7); even layers self-attend."""
import sys, json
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
nl = len(ad.slots) // 2
print(len(ad.slots), "slots,", nl, "layers", flush=True)


def shift(keep):
    for j, (_, _, m) in enumerate(ad.slots):
        m.B.data.copy_(B0[j] if keep(j // 2, j % 2) else torch.zeros_like(B0[j]))
    return np.array([A.path(lab.chunk(o, i))[-1, :2] - b for (o, i), b in zip(items, base)])


full = shift(lambda L, k: True); ref = full.mean(0)
print(f"full adapter shift {np.round(ref * 100, 1)} cm", flush=True)
frac = lambda s: float((s.mean(0) @ ref) / (ref @ ref))
only = {L: frac(shift(lambda l, k, L=L: l == L)) for L in range(nl)}
drop = {L: frac(shift(lambda l, k, L=L: l != L)) for L in range(nl)}
print("layer:        " + " ".join(f"{L:5d}" for L in range(nl)))
print("only this:    " + " ".join(f"{only[L]:5.2f}" for L in range(nl)))
print("without this: " + " ".join(f"{drop[L]:5.2f}" for L in range(nl)))
print(f"odd layers only {frac(shift(lambda l, k: l % 2 == 1)):.2f}, even layers only {frac(shift(lambda l, k: l % 2 == 0)):.2f}, "
      f"q only {frac(shift(lambda l, k: k == 0)):.2f}, v only {frac(shift(lambda l, k: k == 1)):.2f}", flush=True)
lora.detach(policy, ad)
