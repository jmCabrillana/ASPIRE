"""E121b: per KV-head split of the state-token read at expert L1 and L3 (E121: these two cross-attention layers carry ~85-94% of
the proprio effect on both the near-term pull and the descent). Patch the state token's expert k/v (OUTPUT of the expert's
k_proj/v_proj, 64 dims of one KV head) from B (believed eef at memorised place) into A. Also per query head: patch the head's
attention OUTPUT (o_proj input slice) for all action tokens from B into A. Out: outputs/s7/e121b.json"""
import sys, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A, knobs
from steer.hooks import layers

policy, lab, _ = A.load()
K = knobs.load("transport", 0)
EXP = layers(policy, 'expert')
rows = [r for r in json.load(open("outputs/s3/e47.json")) if not r["success"]][::3]
LS = (1, 3)


def run(ob, instr, v, mode=None, data=None):
    hs, cap = [], {}
    for L in LS:
        at = EXP[L].self_attn
        if mode == 'capture':
            for nm in 'kv':
                mod = at.k_proj if nm == 'k' else at.v_proj
                hs.append(mod.register_forward_hook(lambda m, i, o, L=L, nm=nm: [cap.setdefault((L, nm), o[0, -1].clone()), None][1]))
            hs.append(at.o_proj.register_forward_pre_hook(lambda m, i, L=L: [cap.setdefault(('o', L), []).append(i[0].clone()), None][1]))
        elif mode == 'kv' and data[0] == L:
            _, g, cap_b = data
            for nm in 'kv':
                mod = at.k_proj if nm == 'k' else at.v_proj
                def post(m, i, o, row=cap_b[(L, nm)], g=g):
                    o = o.clone(); o[0, -1, g * 64:(g + 1) * 64] = row[g * 64:(g + 1) * 64]; return o
                hs.append(mod.register_forward_hook(post))
        elif mode == 'o' and data[0] == L:
            _, h, cap_b = data
            st = {'i': 0}
            def pre(m, i, h=h, seq=cap_b[('o', L)], st=st):
                x = i[0].clone(); src = seq[min(st['i'], len(seq) - 1)]; st['i'] += 1
                x[..., h * 64:(h + 1) * 64] = src[..., h * 64:(h + 1) * 64]; return (x,)
            hs.append(at.o_proj.register_forward_pre_hook(pre))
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
    row = dict(A=fa.tolist(), B=fb.tolist())
    for L in LS:
        for g in range(5):
            row[f'L{L}kv{g}'] = run(o, ep.instruction, v, 'kv', (L, g, cap))[0].tolist()
        for h in range(15):
            row[f'L{L}o{h}'] = run(o, ep.instruction, v, 'o', (L, h, cap))[0].tolist()
    res.append(row); print(len(res), flush=True)
json.dump(res, open('outputs/s7/e121b.json', 'w'))
A_ = np.array([r['A'] for r in res]); dBA = (np.array([r['B'] for r in res]) - A_).mean(0)
for k in [k for k in res[0] if k not in ('A', 'B')]:
    P = (np.array([r[k] for r in res]) - A_).mean(0) / dBA
    print(k, 'fraction (x10, y10, z10):', np.round(P, 2))
