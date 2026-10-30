"""E56 (build): retrieval keys for the swap AdapterBank. Key = agentview image tokens (64 x 960, un-pooled, normalised) of VLM layer 2
MLP output on the FIRST observation of an episode (E53: 97% class accuracy). Classes: trained spatial 2/4/5 (frozen recordings;
adapter OFF) and spatial_swap 2/4/5 (adapter kbdistil_swap2 / kbdistil_all_swap4 / kbdistil_all_swap5), from development
episodes 0-9 only. Saves library/adapters/bank_keys.pt {class: {"key": tensor, "adapter": name | None}}."""
import sys, glob
sys.path[:0] = ['library', '.']
import torch
from steerlib import analysis as A

policy, lab, _ = A.load()
CL = {"trained2": (glob.glob("outputs/programs/rec10/libero_spatial__2/*.npz") + glob.glob("outputs/programs/none/libero_spatial__2/*.npz"), None),
      "trained4": (glob.glob("outputs/programs/rec10/libero_spatial__4/*.npz") + glob.glob("outputs/programs/none/libero_spatial__4/*.npz"), None),
      "trained5": (glob.glob("outputs/programs/rec10/libero_spatial__5/*.npz") + glob.glob("outputs/programs/none/libero_spatial__5/*.npz"), None),
      "swap2": ([f"outputs/programs/dest_swap_kb/libero_spatial_swap__2/episode_{e}.npz" for e in range(10)], "kbdistil_swap2_expert"),
      "swap4": ([f"outputs/programs/dest_swap_kb/libero_spatial_swap__4/episode_{e}.npz" for e in range(10)], "kbdistil_all_swap4_expert"),
      "swap5": ([f"outputs/programs/dest_swap_kb/libero_spatial_swap__5/episode_{e}.npz" for e in range(10)], "kbdistil_all_swap5_expert")}
out = {}
for c, (files, ad) in CL.items():
    ks = []
    for f in sorted(files):
        ep = lab.load(f)
        k = lab.capture(ep.obs(0), ep.instruction, "vlm", [2])[2][0:64].flatten()
        ks.append(k / k.norm())
    out[c] = {"key": torch.stack(ks).mean(0), "adapter": ad, "n": len(ks)}
    print(c, len(ks), flush=True)
torch.save(out, "library/adapters/bank_keys.pt")
