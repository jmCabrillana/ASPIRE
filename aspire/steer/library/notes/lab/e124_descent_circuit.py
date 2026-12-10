"""E124 (targets 1+2): a COMPILED DESCENT RE-ROUTE. The descent gate of the VLA is anchored on proprioception (E61, E88, E121-122:
three KV heads of expert L1/L3 read 'hand at my memorised place' from the state token; removing it makes hovering worse). The
expert nevertheless knows from the images that it holds the object over the plate (E123: AUC 0.93 leave-layout-out at L2-L8,
proprio alone 0.62). Circuit: two APPENDED units in expert L4's MLP (steerlib/wcircuit.py ramp): gate = alpha x logistic probe
'holding & over the plate' (bias via the constant row), output = closed-form z knob at L4 (prerelease knobs, E42) with dose DZ.
Offline checks: hover frames (failed kb hovers, lever on), far transport frames, trained-layout chunks (damage), reach frames.
Args: [alpha] [T] [DZ]. Out: library/edits/descent_circuit_L4.pt, outputs/s7/e124.json"""
import sys, json, glob
sys.path[:0] = ['library', '.']
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from steerlib import analysis as A, knobs
from steerlib.wcircuit import Circuit, const_row
from steer.hooks import layers

LAYER = 4
ALPHA = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
T = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
DZ = float(sys.argv[3]) if len(sys.argv) > 3 else -0.08
MARGIN = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
D = torch.load('outputs/s7/e118.pt'); R = D['rows']
lay = np.array([(r['suite'][-4:] == 'swap') * 100 + r['task'] for r in R])
delta = np.array([r['delta'] for r in R]); med = {l: np.median(delta[lay == l], 0) for l in set(lay)}
eef = np.array([r['eef'] for r in R]); place = np.array([r['place'] for r in R])
goal = place[:, :2] + np.array([med[l] for l in lay])
q = np.array([r['grip'][0] for r in R]); hold = (q > 0.0005) & (q < 0.03)
d = np.linalg.norm(eef[:, :2] - goal, axis=1); dz = eef[:, 2] - place[:, 2]
pos = hold & (d < 0.05) & (dz > -0.03) & (dz < 0.25)
neg = (hold & (d > 0.09)) | ~hold
m = pos | neg
X = D['X'][LAYER]['last'].float()
mu, sd = X.mean(0), X.std(0) + 1e-6
clf = LogisticRegression(C=0.05, max_iter=5000, class_weight='balanced').fit(((X - mu) / sd)[m].numpy(), pos[m].astype(int))
w = torch.tensor(clf.coef_[0], dtype=torch.float32) / sd
b = float(clf.intercept_[0]) - float(w @ mu)
crow, cv = const_row(X)
print(f'probe train acc {clf.score(((X - mu) / sd)[m].numpy(), pos[m].astype(int)):.3f}; const row CV {cv:.3f}', flush=True)
logit = X @ w + b * (X @ crow)
print('logit on pos: median', float(logit[torch.tensor(pos)].median()), 'neg: median', float(logit[torch.tensor(neg)].median()),
      'p95 neg', float(logit[torch.tensor(neg)].quantile(0.95)), 'p05 pos', float(logit[torch.tensor(pos)].quantile(0.05)))

Kz = knobs.load('prerelease', LAYER)
write = Kz['P'][:, 2] * DZ                          # full z-knob vector when the ramp saturates
C = Circuit(LAYER)
C.ramp(gate=ALPHA * (w + (b - MARGIN) * crow), const=crow, T=T, write=write, name='descend')
C.save(f'library/edits/descent_circuit_L{LAYER}_a{ALPHA}_dz{DZ}_m{MARGIN}.pt', alpha=ALPHA, T=T, DZ=DZ, margin=MARGIN, source='E124 probe on E118 captures',
       probe_w=w, probe_b=b)
print('circuit params', C.n_params(), 'units', C.n, flush=True)

policy, lab, _ = A.load()
K0 = knobs.load('transport', 0)
gate_log = []
h = layers(policy, 'expert')  # hook on the grown gate_proj is attached inside run()


def run(ob, instr, v=None, circuit=False):
    ctxs = []
    if circuit:
        cm = C.attached(policy); cm.__enter__(); ctxs.append(cm)
        mlp = h[LAYER].mlp
        hk = mlp.gate_proj.register_forward_hook(lambda mod, i, o: [gate_log.append(float(o[0, :, -2].float().mean())), None][1])
    try:
        if v is not None:
            with lab.edit('expert', 0, lambda x: x + v.to(x.dtype)):
                a = lab.chunk(ob, instr)
        else:
            a = lab.chunk(ob, instr)
    finally:
        if circuit:
            hk.remove()
            for c in ctxs: c.__exit__(None, None, None)
    return a


def f3(a):
    F = knobs.features(a); return np.array([F['x10'], F['y10'], F['z10'], F['z']]) * 100


res = {}
rows47 = [r for r in json.load(open('outputs/s3/e47.json')) if not r['success']][::3]
hov = {'frozen': [], 'circuit': []}; gates = []
for r in rows47:
    f = f"outputs/programs/dest_swap_kb/libero_spatial_swap__{r['task']}/episode_{r['ep']}.npz"
    pl = np.array([x for x in json.load(open(f.replace('.npz', '.json')))['trace']['log'] if x['key'] == 'place'][0]['value']['delta_cm']) / 100
    ep = lab.load(f); i = list(ep.data['t']).index(r['t']); v = knobs.vector(K0, x=pl[0], y=pl[1]).cuda()
    hov['frozen'].append(f3(run(ep.obs(i), ep.instruction, v)))
    gate_log.clear(); hov['circuit'].append(f3(run(ep.obs(i), ep.instruction, v, True))); gates.append(np.mean(gate_log[-10:]))
for k, vv in hov.items():
    H = np.array(vv); res[f'hover_{k}'] = dict(mean=H.mean(0).round(2).tolist(), pdesc=float((H[:, 2] < -2).mean()))
res['hover_gate'] = float(np.mean(gates)); print('hover', res, flush=True)

# transport (far, lifted) and trained-layout chunks
tf = []
for f in sorted(glob.glob('outputs/programs/dest_swap_kb/libero_spatial_swap__*/episode_*.npz'))[::4]:
    tr = json.load(open(f.replace('.npz', '.json')))['trace']
    on = next((e['t'] for e in tr['log'] if e['key'] == 'lever_on'), None)
    if on is None: continue
    pl = np.array([x for x in tr['log'] if x['key'] == 'place'][0]['value']['delta_cm']) / 100
    task = int(f.split('__')[1].split('/')[0]); ref = np.load(f'library/references/libero_spatial__{task}.npz')['place']
    ep = lab.load(f)
    for i, t in enumerate(ep.data['t']):
        e = ep.data['robot0_eef_pos'][i]
        if t >= on and np.linalg.norm(e[:2] - (ref[:2] + pl)) > 0.12 and e[2] > ref[2] + 0.03:
            tf.append((ep, i, knobs.vector(K0, x=pl[0], y=pl[1]).cuda())); break
TA, TB, tg = [], [], []
for ep, i, v in tf:
    TA.append(f3(run(ep.obs(i), ep.instruction, v))); gate_log.clear(); TB.append(f3(run(ep.obs(i), ep.instruction, v, True))); tg.append(np.mean(gate_log[-10:]))
res['transport'] = dict(n=len(tf), frozen_z10=float(np.mean([a[2] for a in TA])), circuit_z10=float(np.mean([a[2] for a in TB])),
                        pdesc_frozen=float(np.mean([a[2] < -2 for a in TA])), pdesc_circuit=float(np.mean([a[2] < -2 for a in TB])), gate=float(np.mean(tg)))
print('transport', res['transport'], flush=True)
dm, dz_tr, gtr, phase = [], [], [], []
for f in sorted(glob.glob('outputs/programs/none/libero_spatial__*/episode_0.npz')):
    ep = lab.load(f)
    for i in range(len(ep)):
        a0 = run(ep.obs(i), ep.instruction); gate_log.clear(); a1 = run(ep.obs(i), ep.instruction, None, True)
        dm.append(np.abs(np.clip(a1[:, :3], -1, 1) - np.clip(a0[:, :3], -1, 1)).sum(0).sum() * 0.95)
        dz_tr.append((f3(a1) - f3(a0))[3]); gtr.append(np.mean(gate_log[-10:]))
        qq = ep.data['robot0_gripper_qpos'][i][0]; phase.append('hold' if 0.0005 < qq < 0.03 else 'free')
dm, dz_tr, gtr, phase = map(np.array, (dm, dz_tr, gtr, phase))
res['trained'] = dict(n=len(dm), damage_cm_mean=float(dm.mean()), damage_cm_p90=float(np.percentile(dm, 90)),
                      frac_changed_gt1cm=float((dm > 1).mean()), free_damage=float(dm[phase == 'free'].mean()),
                      hold_damage=float(dm[phase == 'hold'].mean()), dz_end_hold=float(dz_tr[phase == 'hold'].mean()),
                      gate_free=float(gtr[phase == 'free'].mean()), gate_hold=float(gtr[phase == 'hold'].mean()))
print('trained', res['trained'], flush=True)
json.dump(res, open(f'outputs/s7/e124_a{ALPHA}_T{T}_dz{DZ}_m{MARGIN}.json', 'w'), indent=1)
