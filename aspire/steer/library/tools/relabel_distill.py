"""E68: INTERNAL RELABELLING of program-carry hybrid successes, then self-distillation (E50 recipe).
Hybrid data distil badly because the program-carried actions are foreign to the policy (E57). Here every training label is the
VLA's own: for each saved chunk start of a successful carry_handback4 episode (real state restored where the program had shifted it)
  - before the program takes over (reach, grasp): the executed actions (the VLA's own), truncated at the take-over;
  - program carry chunks: RELABELLED with the VLA's own predicted chunk steered by the E42 knobs toward the tracked destination
    (x, y = the tracked place offset), i.e. what the internal controller would have done from that state;
  - hand-back chunks: the executed actions (the VLA's own, produced under the virtual frame), with the REAL state as input,
    truncated at the next nudge; nudge chunks are skipped.
Usage: relabel_distill.py <name> <steps> <npz...>   -> library/adapters/<name>.pt/.json (expert q/v, rank 8)."""
import json
import sys

sys.path[:0] = ['library', '.']
import numpy as np
import torch

from steer import lora
from steerlib import analysis as A, knobs

name, steps, files = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
OFFSETS = [np.array([0.02, 0]), np.array([-0.02, 0]), np.array([0, 0.02]), np.array([0, -0.02]), np.array([0.03, 0.03]),
           np.array([-0.03, -0.03])]
policy, lab, _ = A.load()
K = knobs.load("transport", 0)
z = torch.zeros(1, 7)
MEAN = policy.post(z.cuda()).squeeze(0).float().cpu()
STD = policy.post(z.cuda() + 1).squeeze(0).float().cpu() - MEAN
data, stats = [], {"vla": 0, "carry": 0, "handback": 0, "skipped": 0}
for f in files:
    ep = lab.load(f)
    if not ep.success:
        continue
    log = json.load(open(f.replace(".npz", ".json")))["trace"]["log"]
    d0 = np.array([x for x in log if x["key"] == "place"][0]["value"]["delta_cm"]) / 100
    t_c = next((x["t"] for x in log if x["key"] == "takeover"), None)
    events = sorted([(x["t"], x["key"], x["value"]) for x in log if x["key"] in ("handback", "nudge")])
    ts = list(ep.data["t"])
    for i, t in enumerate(ts):
        mode, delta, t_end = "vla", np.zeros(2), t_c
        if t_c is not None and t >= t_c:
            mode = "carry"
            for (te, k, v) in events:
                if te <= t:
                    if k == "handback":
                        mode = "handback"
                    elif k == "nudge":
                        mode, delta = "nudge", d0 + OFFSETS[v["k"]]
            if mode == "handback":
                n_nudges = sum(1 for (te, k, v) in events if k == "nudge" and te <= t)
                delta = d0 if n_nudges == 0 else d0 + OFFSETS[[v for (te, k, v) in events if k == "nudge" and te <= t][-1]["k"]]
                t_end = next((te for (te, k, v) in events if k == "nudge" and te > t), None)
        o = ep.obs(i)
        if mode == "nudge":
            stats["skipped"] += 1
            continue
        if mode == "handback":
            o = dict(o); o["robot0_eef_pos"] = o["robot0_eef_pos"] + np.r_[delta, 0.0]     # restore the real state
        if mode == "carry":
            v = knobs.vector(K, x=d0[0], y=d0[1]).cuda()
            with lab.edit("expert", 0, lambda x, v=v: x + v.to(x.dtype)):
                acts = torch.from_numpy(lab.chunk(o, ep.instruction)).float()
            n = 50
        else:
            t0 = t - 1
            stop = (t_end - 1) if t_end is not None else len(ep.data["actions"])
            acts = torch.from_numpy(ep.data["actions"][t0:min(t0 + 50, stop)]).float()
            n = len(acts)
            if n == 0:
                stats["skipped"] += 1
                continue
        b = policy.batch(o, ep.instruction)
        b["action"] = torch.cat([acts, acts[-1:].repeat(50 - n, 1)]).unsqueeze(0)
        b["action_is_pad"] = torch.tensor([[False] * n + [True] * (50 - n)])
        data.append(b); stats[mode] += 1
print(len(data), "training chunks", stats, flush=True)
ad = lora.attach(policy, targets=("q_proj", "v_proj"), where="expert", rank=8)
vla = policy.policy
for p in vla.parameters():
    p.requires_grad_(False)
params = list(ad.parameters())
for p in params:
    p.requires_grad_(True)
opt = torch.optim.AdamW(params, lr=1e-4)
torch.manual_seed(0)
vla.train()
losses = []
for s in range(steps):
    loss, _ = vla.forward(policy.pre(dict(data[s % len(data)])))
    opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss))
    if (s + 1) % 100 == 0:
        print(f"step {s + 1}: loss {np.mean(losses[-100:]):.4f}", flush=True)
vla.eval()
lora.save(ad, f"library/adapters/{name}.pt")
json.dump({"where": "expert", "rank": 8, "targets": ["q_proj", "v_proj"], "steps": steps, "episodes": files,
           "n_success_episodes": sum(1 for f in files if lab.load(f).success), "n_chunks": len(data), "chunk_modes": stats,
           "final_loss": float(np.mean(losses[-20:])), "source": "E68 internal relabelling of carry_handback4 successes"},
          open(f"library/adapters/{name}.json", "w"), indent=1)
lora.detach(policy, ad)
print("saved", name)
