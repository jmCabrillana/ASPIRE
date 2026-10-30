"""E54: why does the self-distilled adapter beat its teacher (9/10 vs 4/10)? Hypothesis: besides the destination, it learned the
RELEASE at the new place (restores the countdown that stays frozen under the lever, E47). On near-goal holding chunks of kb
episodes on spatial_swap 2 (eps 10-19, unseen by the adapter; hand within 12 cm of the tracked goal, low), predicted chunk:
  frozen+lever (P8 @ tracked delta, the teacher without feedback), adapter alone, adapter + lever.
Metrics: release_at distribution, and per episode the change of release_at between consecutive chunks (countdown = -10)."""
import sys, json, glob
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A, knobs
from steer import lora

policy, lab, _ = A.load()
K = knobs.load("transport", 0)
rows = json.load(open("outputs/s3/e47.json"))
items = []
for e in range(10, 20):
    f = f"outputs/programs/dest_swap_kb/libero_spatial_swap__2/episode_{e}.npz"
    tr = json.load(open(f.replace(".npz", ".json")))
    pl = [x for x in tr["trace"]["log"] if x["key"] == "place"][0]["value"]["delta_cm"]
    ref = np.load("library/references/libero_spatial__2.npz"); goal = ref["place"][:2] + np.array(pl) / 100
    ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]; X = ep.data["robot0_eef_pos"]
    for i in range(len(ep)):
        if 0.0005 < q[i] < 0.03 and X[i, 2] < ref["place"][2] + 0.08 and np.linalg.norm(X[i, :2] - goal) < 0.12:
            items.append((e, i, ep.obs(i), ep.instruction, knobs.vector(K, x=pl[0] / 100, y=pl[1] / 100).cuda()))
print(len(items), "near-goal chunks from", len(set(x[0] for x in items)), "episodes", flush=True)


def rel(o, ins, v):
    if v is None:
        return knobs.features(lab.chunk(o, ins))["release_at"]
    with lab.edit("expert", 0, lambda x: x + v.to(x.dtype)):
        return knobs.features(lab.chunk(o, ins))["release_at"]


res = {"frozen+lever": [rel(o, ins, v) for _, _, o, ins, v in items]}
ad = lora.attach(policy, targets=("q_proj", "v_proj"), where="expert", rank=8)
lora.load(ad, "library/adapters/kbdistil_swap2_expert.pt")
res["adapter"] = [rel(o, ins, None) for _, _, o, ins, v in items]
res["adapter+lever"] = [rel(o, ins, v) for _, _, o, ins, v in items]
lora.detach(policy, ad)
for k, r in res.items():
    r = np.array(r)
    steps = []
    for e in set(x[0] for x in items):
        seq = [r[j] for j, x in enumerate(items) if x[0] == e]
        steps += list(np.diff(seq))
    print(f"{k:14s} release_at median {np.median(r):4.0f}  P(<10) {(r < 10).mean():.2f}  P(none) {(r == 50).mean():.2f}  "
          f"change per re-plan median {np.median(steps) if steps else float('nan'):+.0f}", flush=True)
