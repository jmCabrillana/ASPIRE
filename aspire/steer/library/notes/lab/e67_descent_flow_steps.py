"""E67: is WHETHER to descend also decided at the end of denoising? Failed-hover chunks of kb (E60 setup, lever on); the prefix KV
computed with the virtual-frame state (eef - delta: restores the descent, E60) is swapped in for the real-state prefix only at a
subset of flow steps. Planned descent in the executed 10 steps (z10, cm)."""
import sys, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A, knobs

exec(open("library/notes/lab/e64_destination_flow_steps.py").read().split("subsets = {")[0].split("INS = [")[0])
M = policy.policy.model
orig_denoise = M.denoise_step
store = {}


def capture_prefix(o, ins, edit):
    def grab(x_t, prefix_pad_masks, past_key_values, timestep):
        store.setdefault("kv", (past_key_values, prefix_pad_masks))
        return orig_denoise(x_t=x_t, prefix_pad_masks=prefix_pad_masks, past_key_values=past_key_values, timestep=timestep)
    store.clear(); M.denoise_step = grab
    try:
        with edit():
            lab.chunk(o, ins)
    finally:
        M.denoise_step = orig_denoise
    return store["kv"]


def chunk_with(o, ins, kvB, S, edit):
    st = {"i": 0}

    def patched(x_t, prefix_pad_masks, past_key_values, timestep):
        i = st["i"]; st["i"] += 1
        if i in S:
            past_key_values, prefix_pad_masks = kvB
        return orig_denoise(x_t=x_t, prefix_pad_masks=prefix_pad_masks, past_key_values=past_key_values, timestep=timestep)
    M.denoise_step = patched
    try:
        with edit():
            return lab.chunk(o, ins)
    finally:
        M.denoise_step = orig_denoise


K = knobs.load("transport", 0)
rows = [r for r in json.load(open("outputs/s3/e47.json")) if not r["success"]][::3]
subsets = {"none": set(), "all": set(range(10)), "first 5": set(range(5)), "last 5": set(range(5, 10)), "last 3": {7, 8, 9}, "last 1": {9}}
res = {k: [] for k in subsets}
for r in rows:
    f = f"outputs/programs/dest_swap_kb/libero_spatial_swap__{r['task']}/episode_{r['ep']}.npz"
    pl = np.array([x for x in json.load(open(f.replace(".npz", ".json")))["trace"]["log"] if x["key"] == "place"][0]["value"]["delta_cm"]) / 100
    ep = lab.load(f); i = list(ep.data["t"]).index(r["t"]); o = ep.obs(i)
    v = knobs.vector(K, x=pl[0], y=pl[1]).cuda()
    edit = lambda: lab.edit("expert", 0, lambda x: x + v.to(x.dtype))
    vf = dict(o); vf["robot0_eef_pos"] = o["robot0_eef_pos"] - np.r_[pl, 0.0]
    kvB = capture_prefix(vf, ep.instruction, edit)
    for k, S in subsets.items():
        res[k].append(knobs.features(chunk_with(o, ep.instruction, kvB, S, edit))["z10"] * 100)
print(len(rows), "failed-hover chunks; planned z in the executed 10 steps (median cm) with the virtual-frame prefix at:")
print(" | ".join(f"{k}: {np.median(v):+.1f}" for k, v in res.items()))
