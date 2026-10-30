"""E69: MINIMAL SUFFICIENT ADAPTER. From the same 6 kb successes (spatial_swap 2, eps 0-9), train restricted LoRA adapters (rank 8,
300 steps, same recipe) and measure offline the fraction of the lever's place shift each reproduces on holding chunks of unseen
eps 10-19 (E50 metric; full q/v adapter: 0.65): all-layer v only, all-layer q only, odd (cross-attention) layers q/v, even layers,
top-4 layers of E62 (0, 11, 13, 14) q/v, L11 q/v only, L11 v only. Parameter counts reported. Saves library/adapters/min_*.pt."""
import sys, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A, knobs
from steer import lora

policy, lab, _ = A.load()
K = knobs.load("transport", 0)
eps = [lab.load(f"outputs/programs/dest_swap_kb/libero_spatial_swap__2/episode_{e}.npz") for e in (0, 1, 3, 4, 5, 8)]
items = []
for e in range(10, 20):
    f = f"outputs/programs/dest_swap_kb/libero_spatial_swap__2/episode_{e}.npz"
    ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]
    pl = np.array([x for x in json.load(open(f.replace(".npz", ".json")))["trace"]["log"] if x["key"] == "place"][0]["value"]["delta_cm"]) / 100
    items += [(ep.obs(i), ep.instruction, pl) for i in range(len(ep)) if 0.0005 < q[i] < 0.03 and ep.data["robot0_eef_pos"][i, 2] > 1.0][::3]
items = items[:12]
base, lev = [], []
for o, ins, d in items:
    base.append(A.path(lab.chunk(o, ins))[-1, :2])
    v = knobs.vector(K, x=d[0], y=d[1]).cuda()
    with lab.edit("expert", 0, lambda x, v=v: x + v.to(x.dtype)):
        lev.append(A.path(lab.chunk(o, ins))[-1, :2])
CFG = {"all q,v": (("q_proj", "v_proj"), None), "all v": (("v_proj",), None), "all q": (("q_proj",), None),
       "odd q,v": (("q_proj", "v_proj"), list(range(1, 16, 2))), "even q,v": (("q_proj", "v_proj"), list(range(0, 16, 2))),
       "top4 q,v (0,11,13,14)": (("q_proj", "v_proj"), [0, 11, 13, 14]), "L11 q,v": (("q_proj", "v_proj"), [11]),
       "L11 v": (("v_proj",), [11])}
for name, (targets, which) in CFG.items():
    ad = lora.attach(policy, targets=targets, where="expert", rank=8, which=which)
    torch.manual_seed(0)
    losses = lora.train(policy, ad, eps, steps=300, lr=1e-4, log_every=0)
    npar = sum(p.numel() for p in ad.parameters())
    fr = []
    for (o, ins, d), e0, eL in zip(items, base, lev):
        s = eL - e0
        if s @ s > 1e-6:
            fr.append(float((A.path(lab.chunk(o, ins))[-1, :2] - e0) @ s / (s @ s)))
    tag = name.replace(" ", "_").replace(",", "").replace("(", "").replace(")", "")
    lora.save(ad, f"library/adapters/min_{tag}.pt")
    json.dump({"where": "expert", "rank": 8, "targets": list(targets), "which": which, "steps": 300, "n_success_episodes": 6,
               "n_chunks": 92, "source": "E69 minimal adapter from the kbdistil_swap2 data"}, open(f"library/adapters/min_{tag}.json", "w"))
    lora.detach(policy, ad)
    print(f"{name:24s} params {npar:7d}  final loss {np.mean(losses[-20:]):.3f}  reproduces {np.median(fr):.2f} of the lever shift", flush=True)
