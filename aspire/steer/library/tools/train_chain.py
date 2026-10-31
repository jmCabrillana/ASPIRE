"""CHAINED / CURRICULUM DISTILLATION (session 4): distil lever-steered carries that did NOT succeed (the destination was out of
the lever's range) into an adapter, so that the next round's lever starts nearer. Each episode is cut at the chunk where the
held object came closest to GOAL (x, y), only episodes that came within MAXD of it and kept holding are used; actions are the
VLA's own (lever-steered). Usage: train_chain.py <name> <goal_x> <goal_y> <maxd> <steps> <npz> [...]
Env: WHERE (expert), RANK (8). Writes library/adapters/<name>.pt/.json."""
import os, sys, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steer import lora
from steerlib import analysis as A
name, gx, gy, maxd, steps, files = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), sys.argv[6:]
policy, lab, _ = A.load()
eps, used = [], []
for f in files:
    ep = lab.load(f)
    q = ep.data["robot0_gripper_qpos"][:, 0]; xy = ep.data["robot0_eef_pos"][:, :2]
    held = (q > 0.0015) & (q < 0.03)
    if not held.any():
        continue
    d = np.where(held, np.linalg.norm(xy - [gx, gy], axis=1), 9.0)
    k = int(np.argmin(d))
    if d[k] > maxd:
        print(f, "closest", round(float(d[k]), 3), "skip"); continue
    ep.data["t"] = ep.data["t"][:k + 1]
    eps.append(ep); used.append((f, k + 1, round(float(d[k]), 3)))
    print(f, "chunks", k + 1, "closest", round(float(d[k]), 3))
print(len(eps), "episodes,", sum(len(e) for e in eps), "chunks")
ad = lora.attach(policy, targets=("q_proj", "v_proj"), where=os.environ.get("WHERE", "expert"), rank=int(os.environ.get("RANK", "8")))
torch.manual_seed(0)
losses = lora.train(policy, ad, eps, steps=steps, lr=1e-4, log_every=max(steps // 4, 1))
lora.save(ad, f"library/adapters/{name}.pt")
json.dump({"where": os.environ.get("WHERE", "expert"), "rank": int(os.environ.get("RANK", "8")), "alpha": 16, "targets": ["q_proj", "v_proj"],
           "steps": steps, "goal": [gx, gy], "maxd": maxd, "episodes": used, "n_chunks": sum(len(e) for e in eps),
           "final_loss": sum(losses[-20:]) / 20, "kind": "chained curriculum (unsuccessful lever-steered carries)"},
          open(f"library/adapters/{name}.json", "w"), indent=1)
lora.detach(policy, ad)
print("saved", name)
