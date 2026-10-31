"""E78 (build): layout keys v2 = bank_keys.pt + the layouts the place bank learned by itself (swap 8, swap 0: first frames of
development episodes 0-9 of its own runs), mapped to the adapters self-distilled from its own successes (pb_swap8: 6, pb_swap0: 2).
Saves library/adapters/bank_keys_v2.pt."""
import sys, glob
sys.path[:0] = ['library', '.']
import torch
from steerlib import analysis as A
policy, lab, _ = A.load()
out = torch.load("library/adapters/bank_keys.pt")
for c, ad in {"swap8": "pb_swap8", "swap0": "pb_swap0"}.items():
    t = c[4:]
    ks = []
    for e in range(10):
        ep = lab.load(f"outputs/programs/place_bank2/libero_spatial_swap__{t}/episode_{e}.npz")
        k = lab.capture(ep.obs(0), ep.instruction, "vlm", [2])[2][0:64].flatten(); ks.append(k / k.norm())
    out[c] = {"key": torch.stack(ks).mean(0), "adapter": ad, "n": len(ks)}
    sims = [float(k @ out[c]["key"] / out[c]["key"].norm()) for k in ks]
    print(c, "self-sim", [round(s, 3) for s in sims[:5]])
torch.save(out, "library/adapters/bank_keys_v2.pt")
