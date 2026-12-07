"""E111 (= E103 with the E110 lr fix): multi-task PRIOR adapter in weight space (leave-scene-out). Train one LoRA on all demos of the libero_90 meta-train
tasks outside the validation scenes; score zero-shot on the validation tasks' demos, and one-demo fine-tuning FROM the prior
(demo 0 -> score on demos 1-2) vs from scratch (E102). Args: tag rank steps [targets] [where]"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, '.')
import torch
from library.tools.wspace import *
VAL = {'KITCHEN_SCENE1', 'KITCHEN_SCENE6', 'LIVING_ROOM_SCENE3', 'STUDY_SCENE1'}
tag, rank, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
targets = tuple(sys.argv[4].split(',')) if len(sys.argv) > 4 else ('q_proj', 'v_proj')
where = sys.argv[5] if len(sys.argv) > 5 else 'expert'
cfg = dict(rank=rank, targets=targets, where=where)
out = Path('outputs/s6'); policy, lab = load()
tr = [t['task'] for t in L90 if t['scene'] not in VAL]
va = [t['task'] for t in L90 if t['scene'] in VAL]
eps = [e for t in tr for e in demos('libero_90', t)]
print(len(tr), 'train tasks', len(eps), 'demos', flush=True)
t0 = time.time()
accum = int(sys.argv[6]) if len(sys.argv) > 6 else 8
lr = float(sys.argv[7]) if len(sys.argv) > 7 else 1e-3
prior = fit_mt(policy, eps, steps=steps, accum=accum, lr=lr, log_every=200, **cfg)
torch.save({'cfg': cfg, 'state': prior, 'train_tasks': tr}, f'library/adapters/s6_prior_{tag}.pt')
print('trained', time.time() - t0, flush=True)
e102 = json.loads((out / 'e102.json').read_text())
res = {'cfg': {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()}, 'steps': steps, 'val': {}, 'train_sample': {}}
for t in va:
    e = demos('libero_90', t)
    if len(e) < 2: continue
    r = {'frozen': e102.get(str(t), {}).get('frozen'), 'scratch1': e102.get(str(t), {}).get('demo1'),
         'zeroshot': score(policy, lab, e[1:], prior, cfg)}
    ft = fit(policy, e[:1], init=prior, **cfg)
    r['prior+1mt'] = score(policy, lab, e[1:], fit_mt(policy, e[:1], steps=150, accum=4, lr=3e-4, init=prior, **cfg), cfg)
    r['prior+1'] = score(policy, lab, e[1:], ft, cfg)
    res['val'][t] = r; print('val', t, r, flush=True)
for t in tr[::6]:
    e = demos('libero_90', t)
    res['train_sample'][t] = {'frozen': e102.get(str(t), {}).get('frozen'), 'prior': score(policy, lab, e[1:], prior, cfg)}
v = res['val'].values()
res['mean'] = {k: float(np.mean([x[k] for x in v if x[k] is not None])) for k in ('frozen', 'scratch1', 'zeroshot', 'prior+1', 'prior+1mt')}
print('MEAN', res['mean'])
(out / f'e111_{tag}.json').write_text(json.dumps(res, indent=1))
