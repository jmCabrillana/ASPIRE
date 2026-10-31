"""E75: can the VLM-L2 un-pooled agentview key (swap_bank, E53/E56) tell a KNOWN swap layout (-> its own whole-trajectory adapter)
from a NEW layout that shares the plate location (swap 8, swap 0 -> place-memory fallback)? Cosine of first-frame keys of
eps 10-14 to the stored class keys (built from eps 0-9)."""
import sys, glob
sys.path[:0] = ['library', '.']
import torch
from steerlib import analysis as A
policy, lab, _ = A.load()
keys = torch.load("library/adapters/bank_keys.pt")
for name in ["libero_spatial_swap__2", "libero_spatial_swap__4", "libero_spatial_swap__5", "libero_spatial_swap__0", "libero_spatial_swap__8",
             "libero_spatial_swap__7", "libero_spatial__2", "libero_spatial__8", "libero_spatial_swap__1", "libero_spatial_swap__6"]:
    fs = sorted(glob.glob(f"outputs/programs/*/{name}/episode_1[0-4].npz"))[:4] or sorted(glob.glob(f"outputs/programs/*/{name}/episode_*.npz"))[:4]
    rows = []
    for f in fs:
        ep = lab.load(f)
        k = lab.capture(ep.obs(0), ep.instruction, "vlm", [2])[2][0:64].flatten(); k = k / k.norm()
        s = {c: float(k @ v["key"].to(k.device) / v["key"].norm()) for c, v in keys.items()}
        rows.append({c: round(x, 3) for c, x in s.items()})
    print(name, len(fs)); [print("   ", r) for r in rows[:3]]
