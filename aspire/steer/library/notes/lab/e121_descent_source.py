"""E121 (target 2): WHERE does the proprio state shut the descent? E61/E88 frames (failed kb hovers near the moved goal, knob lever on).
Run A = real obs, B = believed eef moved to the memorised place point (virtual frame: opens the descent AND changes the xy pull).
Patch the STATE token's prefix K/V read at one expert layer from B into A: odd layers through the expert's own k_proj/v_proj
inputs (clean: only the expert's read), even layers through the VLM layer's k/v_proj outputs (also changes the state token's later
VLM layers). Measure executed-10-step descent z10 and pull x10/y10 (cm). Out: outputs/s7/e121.json"""
import sys, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A, knobs
from steer.hooks import layers

policy, lab, _ = A.load()
K = knobs.load("transport", 0)
EXP, VLM = layers(policy, 'expert'), layers(policy, 'vlm')
rows = [r for r in json.load(open("outputs/s3/e47.json")) if not r["success"]][::3]
ST = -1


def run(ob, instr, v, patch=None):
    """patch = (layer, {'k': row, 'v': row}) replace the state token's row."""
    hs = []
    cap = {}
    if patch == 'capture':
        for L in range(16):
            mods = (EXP[L].self_attn.k_proj, EXP[L].self_attn.v_proj) if L % 2 else (VLM[L].self_attn.k_proj, VLM[L].self_attn.v_proj)
            for nm, mod in zip('kv', mods):
                if L % 2:
                    hs.append(mod.register_forward_pre_hook(lambda m, i, L=L, nm=nm: [cap.setdefault((L, nm), i[0][0, ST].clone()), None][1]))
                else:
                    hs.append(mod.register_forward_hook(lambda m, i, o, L=L, nm=nm: [cap.setdefault((L, nm), o[0, ST].clone()), None][1]))
    elif patch is not None:
        for (L, nm), row in patch.items():
            mod = (EXP[L].self_attn.k_proj if nm == 'k' else EXP[L].self_attn.v_proj) if L % 2 else \
                  (VLM[L].self_attn.k_proj if nm == 'k' else VLM[L].self_attn.v_proj)
            if L % 2:
                def pre(m, i, row=row):
                    x = i[0].clone()
                    if x.shape[1] > 1: x[0, ST] = row
                    return (x,)
                hs.append(mod.register_forward_pre_hook(pre))
            else:
                def post(m, i, o, row=row):
                    o = o.clone(); o[0, ST] = row; return o
                hs.append(mod.register_forward_hook(post))
    try:
        with lab.edit("expert", 0, lambda x: x + v.to(x.dtype)):
            F = knobs.features(lab.chunk(ob, instr))
    finally:
        for h in hs: h.remove()
    return np.array([F['x10'], F['y10'], F['z10']]) * 100, cap


res = []
for r in rows:
    f = f"outputs/programs/dest_swap_kb/libero_spatial_swap__{r['task']}/episode_{r['ep']}.npz"
    tr = json.load(open(f.replace(".npz", ".json")))
    pl = np.array([x for x in tr["trace"]["log"] if x["key"] == "place"][0]["value"]["delta_cm"]) / 100
    ep = lab.load(f); i = list(ep.data["t"]).index(r["t"]); o = ep.obs(i)
    v = knobs.vector(K, x=pl[0], y=pl[1]).cuda()
    ob = dict(o); ob["robot0_eef_pos"] = o["robot0_eef_pos"] - np.r_[pl, 0.0]
    fa, _ = run(o, ep.instruction, v)
    fb, cap = run(ob, ep.instruction, v, 'capture')
    row = dict(task=r['task'], ep=r['ep'], t=r['t'], A=fa.tolist(), B=fb.tolist())
    for L in range(16):
        row[f'L{L}'] = run(o, ep.instruction, v, {(L, 'k'): cap[(L, 'k')], (L, 'v'): cap[(L, 'v')]})[0].tolist()
        row[f'L{L}v'] = run(o, ep.instruction, v, {(L, 'v'): cap[(L, 'v')]})[0].tolist()
    row['odd'] = run(o, ep.instruction, v, {(L, n): cap[(L, n)] for L in range(1, 16, 2) for n in 'kv'})[0].tolist()
    row['even'] = run(o, ep.instruction, v, {(L, n): cap[(L, n)] for L in range(0, 16, 2) for n in 'kv'})[0].tolist()
    res.append(row)
    print(r['task'], r['ep'], 'A', np.round(fa, 1), 'B', np.round(fb, 1), 'odd', np.round(row['odd'], 1), 'even', np.round(row['even'], 1), flush=True)
json.dump(res, open('outputs/s7/e121.json', 'w'))
A_ = np.array([r['A'] for r in res]); B_ = np.array([r['B'] for r in res]); dBA = B_ - A_
print('mean A', A_.mean(0).round(2), 'B', B_.mean(0).round(2))
for k in ['odd', 'even'] + [f'L{L}' for L in range(16)] + [f'L{L}v' for L in range(16)]:
    P = np.array([r[k] for r in res]) - A_
    print(k, 'fraction of B-A (x10, y10, z10):', np.round(P.mean(0) / dBA.mean(0), 2))
