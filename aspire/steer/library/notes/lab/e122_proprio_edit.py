"""E122 (target 2): SUBTRACT THE PROPRIO-XY DIRECTION from the heads that read it (E121b: expert L1 KV group 3, L3 groups 1, 3).
1. Jacobian of the state token's VLM key/value (inputs of the expert's k_proj/v_proj at L1, L3) w.r.t. eef x, y (finite differences
   +-8 cm on 24 frames, mean, orthonormalised -> P_L (320 x 2) for K and V).
2. Edit W <- W (I - P P^T) for k_proj/v_proj rows of the chosen KV groups (variants), measure on
   - hover frames (E61/E121, failed kb, lever on): executed descent z10 and pull (x10, y10), vs real and virtual frame;
   - transport frames (kb, holding, > 15 cm from the goal, lever on): z10 (premature descent?);
   - trained layouts (frozen 'none' runs of libero_spatial 0-9, all chunks): chunk change |a' - a| (cm over 50 steps) as damage.
Out: outputs/s7/e122.json, library/edits/proprio_xy_P.pt"""
import sys, json, glob
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A, knobs
from steer.hooks import layers

policy, lab, _ = A.load()
K = knobs.load("transport", 0)
EXP = layers(policy, 'expert')
LS = (1, 3)
rows = [r for r in json.load(open("outputs/s3/e47.json")) if not r["success"]]


def frame(r):
    f = f"outputs/programs/dest_swap_kb/libero_spatial_swap__{r['task']}/episode_{r['ep']}.npz"
    tr = json.load(open(f.replace(".npz", ".json")))
    pl = np.array([x for x in tr["trace"]["log"] if x["key"] == "place"][0]["value"]["delta_cm"]) / 100
    ep = lab.load(f); i = list(ep.data["t"]).index(r["t"])
    return ep, i, pl


def state_kv(ob, instr):
    cap = {}
    hs = []
    for L in LS:
        for nm, mod in (('k', EXP[L].self_attn.k_proj), ('v', EXP[L].self_attn.v_proj)):
            hs.append(mod.register_forward_pre_hook(lambda m, i, L=L, nm=nm: [cap.setdefault((L, nm), i[0][0, -1].float().cpu()), None][1]))
    try:
        lab.chunk(ob, instr)
    finally:
        for h in hs: h.remove()
    return cap

# 1. Jacobians
J = {}
for r in rows[::4][:24]:
    ep, i, pl = frame(r); o = ep.obs(i)
    for ax in (0, 1):
        cs = []
        for s in (-0.08, 0.08):
            ob = dict(o); e = o['robot0_eef_pos'].copy(); e[ax] += s; ob['robot0_eef_pos'] = e
            cs.append(state_kv(ob, ep.instruction))
        for key in cs[0]:
            J.setdefault((key, ax), []).append((cs[1][key] - cs[0][key]) / 0.16)
P = {}
for L in LS:
    for nm in 'kv':
        M_ = torch.stack([torch.stack(J[((L, nm), ax)]).mean(0) for ax in (0, 1)], 1)       # (320, 2)
        cons = [float(torch.nn.functional.cosine_similarity(torch.stack(J[((L, nm), 0)]), M_[:, 0][None]).mean())]
        Q, _ = torch.linalg.qr(M_)
        P[(L, nm)] = Q
        print(f'L{L} {nm}: |J| {M_.norm(dim=0).numpy().round(2)} consistency cos {cons[0]:.2f}', flush=True)
torch.save({f'L{L}{nm}': P[(L, nm)] for (L, nm) in P}, 'library/edits/proprio_xy_P.pt')

VARIANTS = {'circuit': {1: [3], 3: [1, 3]}, 'all_groups': {1: range(5), 3: range(5)}, 'L3_only': {3: [1, 3]}}


class Edit:
    def __init__(self, spec, which='kv', scale=0.0):
        self.spec, self.which, self.scale, self.saved = spec, which, scale, []

    def __enter__(self):
        for L, gs in self.spec.items():
            for nm in self.which:
                W = (EXP[L].self_attn.k_proj if nm == 'k' else EXP[L].self_attn.v_proj).weight
                Q = P[(L, nm)].to(W.device, torch.float32)
                self.saved.append((W, W.data.clone()))
                for g in gs:
                    sl = slice(g * 64, (g + 1) * 64)
                    w = W.data[sl].float()
                    W.data[sl] = (w - (1 - self.scale) * (w @ Q) @ Q.T).to(W.dtype)
        return self

    def __exit__(self, *a):
        for W, w0 in self.saved: W.data.copy_(w0)


def feats(ob, instr, v):
    with lab.edit("expert", 0, lambda x: x + v.to(x.dtype)):
        a = lab.chunk(ob, instr)
    F = knobs.features(a)
    return np.array([F['x10'], F['y10'], F['z10']]) * 100, a

hover = rows[::3]
tf = []
for f in sorted(glob.glob('outputs/programs/dest_swap_kb/libero_spatial_swap__*/episode_*.npz'))[::6]:
    tr = json.load(open(f.replace('.npz', '.json')))['trace']
    on = next((e['t'] for e in tr['log'] if e['key'] == 'lever_on'), None)
    if on is None: continue
    pl = np.array([x for x in tr["log"] if x["key"] == "place"][0]["value"]["delta_cm"]) / 100
    task = int(f.split('__')[1].split('/')[0]); ref = np.load(f'library/references/libero_spatial__{task}.npz')['place']
    ep = lab.load(f)
    for i, t in enumerate(ep.data['t']):
        e = ep.data['robot0_eef_pos'][i]
        if t >= on and np.linalg.norm(e[:2] - (ref[:2] + pl)) > 0.15 and e[2] > ref[2] + 0.03:
            tf.append((ep, i, pl)); break
trained = []
for f in sorted(glob.glob('outputs/programs/none/libero_spatial__*/episode_0.npz')):
    ep = lab.load(f); trained += [(ep, i) for i in range(0, len(ep), 3)]
print(len(hover), 'hover', len(tf), 'transport', len(trained), 'trained chunks', flush=True)

res = {}
def evaluate(name, ctx_factory):
    out = {'hover': [], 'transport': [], 'damage': []}
    with ctx_factory():
        for r in hover:
            ep, i, pl = frame(r); o = ep.obs(i)
            out['hover'].append(feats(o, ep.instruction, knobs.vector(K, x=pl[0], y=pl[1]).cuda())[0].tolist())
        for ep, i, pl in tf:
            out['transport'].append(feats(ep.obs(i), ep.instruction, knobs.vector(K, x=pl[0], y=pl[1]).cuda())[0].tolist())
        for ep, i in trained:
            out['damage'].append(lab.chunk(ep.obs(i), ep.instruction))
    return out

from contextlib import nullcontext
base = evaluate('frozen', nullcontext)
A0 = np.stack(base['damage'])
def summary(name, o):
    h = np.array(o['hover']); t = np.array(o['transport'])
    dmg = np.abs(np.clip(np.stack(o['damage'])[:, :, :3], -1, 1) - np.clip(A0[:, :, :3], -1, 1)).sum(1).mean() * 0.95
    s = dict(hover_mean=h.mean(0).round(2).tolist(), hover_pdesc=float((h[:, 2] < -2).mean()),
             transport_z10=float(t[:, 2].mean().round(2)), transport_pdesc=float((t[:, 2] < -2).mean()), damage_cm=float(round(dmg, 2)))
    res[name] = s; print(name, s, flush=True)
summary('frozen', base)
# virtual frame reference on hover
vf = []
for r in hover:
    ep, i, pl = frame(r); o = ep.obs(i); ob = dict(o); ob['robot0_eef_pos'] = o['robot0_eef_pos'] - np.r_[pl, 0]
    vf.append(feats(ob, ep.instruction, knobs.vector(K, x=pl[0], y=pl[1]).cuda())[0])
print('virtual frame hover', np.mean(vf, 0).round(2), 'pdesc', float((np.array(vf)[:, 2] < -2).mean()), flush=True)
for vn, spec in VARIANTS.items():
    for which in ('kv', 'v'):
        summary(f'{vn}_{which}', evaluate(vn, lambda: Edit(spec, which)))
summary('circuit_kv_x0.5', evaluate('c', lambda: Edit(VARIANTS['circuit'], 'kv', 0.5)))
summary('circuit_kv_x-0.5', evaluate('c', lambda: Edit(VARIANTS['circuit'], 'kv', -0.5)))
json.dump(res, open('outputs/s7/e122.json', 'w'), indent=1)
