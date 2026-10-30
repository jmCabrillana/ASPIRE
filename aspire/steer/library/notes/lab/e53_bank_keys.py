"""E53: retrieval keys for an AdapterBank. First-chunk observation of each episode -> key = mean VLM-layer-L activation (MLP output)
over the agentview image tokens (img), the language tokens (lang), or both. Classes: trained spatial task t (frozen recordings)
and spatial_swap t (kb / adapter / dest_swap_v recordings), t in 0, 2, 4, 5, 7. Leave-one-episode-out nearest key (cosine to
class means): accuracy, and the confusion trained-vs-swap of the same task (the dangerous case: same instruction)."""
import sys, glob, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A

policy, lab, _ = A.load()
LAYERS = [2, 8, 14]
FLAT = len(sys.argv) > 1 and sys.argv[1] == "flat"
data = []
for t in (0, 2, 4, 5, 7):
    tr = sorted(glob.glob(f"outputs/programs/rec10/libero_spatial__{t}/episode_*.npz")) + sorted(glob.glob(f"outputs/programs/none/libero_spatial__{t}/episode_*.npz"))
    sw = sorted(set(glob.glob(f"outputs/programs/dest_swap_kb/libero_spatial_swap__{t}/episode_*.npz") +
                    glob.glob(f"outputs/programs/adapter/libero_spatial_swap__{t}/episode_*.npz") +
                    glob.glob(f"outputs/programs/dest_swap_v/libero_spatial_swap__{t}/episode_*.npz")))[:12]
    for cls, files in ((f"trained{t}", tr), (f"swap{t}", sw)):
        for f in files:
            ep = lab.load(f)
            acts = lab.capture(ep.obs(0), ep.instruction, "vlm", LAYERS)
            n = len(A.tokens(ep.instruction))
            data.append((cls, {L: (acts[L][0:64].flatten() if FLAT else acts[L][0:64].mean(0), acts[L][128:128 + n].mean(0)) for L in LAYERS}))
print({c: sum(1 for d in data if d[0] == c) for c in sorted(set(d[0] for d in data))})
for L in LAYERS:
    for kind in ("img", "lang", "both"):
        def key(d):
            a, b = d[1][L]
            v = a if kind == "img" else b if kind == "lang" else torch.cat([a / a.norm(), b / b.norm()])
            return v / v.norm()
        K = torch.stack([key(d) for d in data]); C = [d[0] for d in data]
        correct, conf = 0, 0
        for i in range(len(data)):
            means = {}
            for c in set(C):
                idx = [j for j in range(len(data)) if C[j] == c and j != i]
                means[c] = K[idx].mean(0)
            pred = max(means, key=lambda c: float(K[i] @ means[c] / means[c].norm()))
            correct += pred == C[i]
            conf += pred != C[i] and pred[-1] == C[i][-1]       # same task, wrong layout
        print(f"VLM L{L:2d} {kind:4s}: accuracy {correct / len(data):.2f}  same-task layout confusions {conf}", flush=True)
