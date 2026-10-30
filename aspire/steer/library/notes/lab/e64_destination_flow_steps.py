"""E64: at which denoising steps does the policy READ the destination from the instruction? Same holding observation, instructions A
and B with different destinations (goal scene: stove / plate / top of the cabinet, as E58). The prefix KV cache (images + language
+ state, computed once per chunk) of B is swapped in for A's at a subset S of the 10 flow steps (denoise_step patched). Fraction of
the endpoint change A -> B reproduced, per subset (first k, last k, single steps). Compare E63 (the knobs act at the last steps)."""
import sys, glob
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A

policy, lab, _ = A.load()
M = policy.policy.model
INS = ["put the bowl on the stove", "put the bowl on the plate", "put the bowl on top of the cabinet"]
obs = []
for t in (1, 8, 4):
    for f in sorted(glob.glob(f"outputs/programs/none/libero_goal__{t}/episode_*.npz"))[:3]:
        ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]
        obs += [ep.obs(i) for i in range(len(ep)) if 0.0005 < q[i] < 0.03][:1]
orig_denoise = M.denoise_step
store = {}


def capture_prefix(o, ins):
    """Run once with instruction ins and keep (past_key_values, prefix_pad_masks) from the first denoise call."""
    def grab(x_t, prefix_pad_masks, past_key_values, timestep):
        store.setdefault("kv", (past_key_values, prefix_pad_masks))
        return orig_denoise(x_t=x_t, prefix_pad_masks=prefix_pad_masks, past_key_values=past_key_values, timestep=timestep)
    store.clear(); M.denoise_step = grab
    try:
        lab.chunk(o, ins)
    finally:
        M.denoise_step = orig_denoise
    return store["kv"]


def chunk_with(o, ins, kvB, S):
    st = {"i": 0}

    def patched(x_t, prefix_pad_masks, past_key_values, timestep):
        i = st["i"]; st["i"] += 1
        if i in S:
            past_key_values, prefix_pad_masks = kvB
        return orig_denoise(x_t=x_t, prefix_pad_masks=prefix_pad_masks, past_key_values=past_key_values, timestep=timestep)
    M.denoise_step = patched
    try:
        return lab.chunk(o, ins)
    finally:
        M.denoise_step = orig_denoise


subsets = {"all": set(range(10)), "first 1": {0}, "first 3": {0, 1, 2}, "first 5": set(range(5)), "last 5": set(range(5, 10)),
           "last 3": {7, 8, 9}, "last 1": {9}}
for i in range(10):
    subsets[f"step {i}"] = {i}
res = {k: [] for k in subsets}
for o in obs:
    for a in range(3):
        for b in range(3):
            if a == b:
                continue
            eA, eB = A.path(lab.chunk(o, INS[a]))[-1, :2], A.path(lab.chunk(o, INS[b]))[-1, :2]
            s = eB - eA
            if np.linalg.norm(s) < 0.03:
                continue
            kvB = capture_prefix(o, INS[b])
            for k, S in subsets.items():
                e = A.path(chunk_with(o, INS[a], kvB, S))[-1, :2]
                res[k].append(float((e - eA) @ s / (s @ s)))
print(f"{len(res['all'])} instruction pairs with > 3 cm endpoint change")
print(" | ".join(f"{k}: {np.median(v):.2f}" for k, v in res.items()))
