"""E59: COMPOSITE (merged) model vs separate adapters. Merge the weight deltas (scale * B A) of the self-distilled adapters for
spatial_swap 2 and spatial_swap 5 into one composite (steer/composite.py format, library/composites/swap2_swap5_merged.pt) and
measure, offline, on holding chunks of each task (kb episodes, lever off), the endpoint shift each model produces as a fraction of
that task's lever shift (E50 metric): adapter of the task alone, the OTHER task's adapter alone, the merged composite (sum), and
the merged composite at half weight each (average)."""
import sys, glob, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A, knobs
from steer import lora
from steer.composite import Composite

policy, lab, _ = A.load()
K = knobs.load("transport", 0)
names = {id(p): n for n, p in policy.policy.named_parameters()}


def deltas(adname):
    meta = json.load(open(f"library/adapters/{adname}.json"))
    ad = lora.attach(policy, targets=tuple(meta["targets"]), where=meta["where"], rank=meta["rank"])
    lora.load(ad, f"library/adapters/{adname}.pt")
    out = {names[id(m.base.weight)]: (m.scale * (m.B @ m.A)).detach().float().cpu() for _, _, m in ad.slots}
    lora.detach(policy, ad)
    return out


D2, D5 = deltas("kbdistil_swap2_expert"), deltas("kbdistil_all_swap5_expert")
merged = {k: D2[k] + D5[k] for k in D2}
Composite(deltas=merged, notes="E59: sum of the weight deltas of kbdistil_swap2_expert and kbdistil_all_swap5_expert").save(
    "library/composites/swap2_swap5_merged.pt")
params = dict(policy.policy.named_parameters())


class applied:
    def __init__(self, D, w=1.0): self.D, self.w = D, w
    def __enter__(self):
        for k, d in self.D.items():
            params[k].data += (self.w * d).to(params[k].device, params[k].dtype)
    def __exit__(self, *a):
        for k, d in self.D.items():
            params[k].data -= (self.w * d).to(params[k].device, params[k].dtype)


def holding(t):
    out = []
    for e in range(10, 20):
        f = f"outputs/programs/dest_swap_kb/libero_spatial_swap__{t}/episode_{e}.npz"
        ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]
        pl = [x for x in json.load(open(f.replace(".npz", ".json")))["trace"]["log"] if x["key"] == "place"][0]["value"]["delta_cm"]
        out += [(ep.obs(i), ep.instruction, np.array(pl) / 100) for i in range(len(ep))
                if 0.0005 < q[i] < 0.03 and ep.data["robot0_eef_pos"][i, 2] > 1.0][::3]
    return out[:12]


frozen_sd = {k: v.detach().clone() for k, v in params.items() if k in merged}
for t, own, other in ((2, D2, D5), (5, D5, D2)):
    items = holding(t)
    base, lev = [], []
    for o, ins, d in items:
        base.append(A.path(lab.chunk(o, ins))[-1, :2])
        v = knobs.vector(K, x=d[0], y=d[1]).cuda()
        with lab.edit("expert", 0, lambda x, v=v: x + v.to(x.dtype)):
            lev.append(A.path(lab.chunk(o, ins))[-1, :2])
    for name, D, w in (("own adapter", own, 1.0), ("other task's adapter", other, 1.0), ("merged (sum)", merged, 1.0),
                       ("merged (average)", merged, 0.5)):
        fr = []
        with applied(D, w):
            for (o, ins, d), e0, eL in zip(items, base, lev):
                s = eL - e0
                if s @ s < 1e-6:
                    continue
                fr.append(float((A.path(lab.chunk(o, ins))[-1, :2] - e0) @ s / (s @ s)))
        print(f"swap {t} ({len(items)} obs): {name:22s} reproduces {np.median(fr):.2f} of the lever shift", flush=True)
assert all(torch.equal(params[k], frozen_sd[k]) for k in frozen_sd), "weights not restored"
print("weights restored")
