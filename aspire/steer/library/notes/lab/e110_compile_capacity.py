"""E110: can the adapter imitate the task at all? Data = demo 0 + successful replays (s6_v7 runs). Train on demo + half of the
replays, score on the other half (real trajectories of the task from other initial states). Variants: steps, rank, sites."""
import json, sys, glob
from pathlib import Path
sys.path.insert(0, '.')
import numpy as np, torch
from library.tools.wspace import *
from steer.lab import Lab
T = int(sys.argv[1])
reps = sorted(glob.glob(f'outputs/adapt/s6_v7/libero_90__{T}/run01/episode_*.npz'))
reps = [Lab.load(f) for f in reps]; reps = [e for e in reps if e.success]
d0 = demos('libero_90', T, [0])
tr, te = d0 + reps[0::2], reps[1::2]
print(T, 'train', len(tr), 'test', len(te), 'chunks', sum(len(e) for e in tr), flush=True)
policy, lab = load()
res = {'frozen': score(policy, lab, te), 'frozen_train': score(policy, lab, tr)}
print(res, flush=True)
V = {
 'demo_only_r8_300': (d0, dict(steps=300), 'fit'),
 'r8_400': (tr, dict(steps=400), 'fit'),
 'r8_1500': (tr, dict(steps=1500), 'fit'),
 'r8_mt400x4': (tr, dict(steps=400, accum=4), 'mt'),
 'r32_mt400x4': (tr, dict(steps=400, accum=4, rank=32), 'mt'),
 'r8_mt400x4_lr3e-4': (tr, dict(steps=400, accum=4, lr=3e-4), 'mt'),
 'all_lin_r8_mt400x4': (tr, dict(steps=400, accum=4, targets=('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')), 'mt'),
 'vlm_r8_mt400x4': (tr, dict(steps=400, accum=4, where='vlm'), 'mt'),
}
for k, (data, c, f) in V.items():
    c = dict(c)
    try:
        st = (fit_mt if f == 'mt' else fit)(policy, data, **c)
    except Exception as e:
        print(k, 'failed', e); continue
    cfg = {x: c[x] for x in ('rank', 'targets', 'where') if x in c}
    res[k] = {'test': score(policy, lab, te, st, cfg), 'train': score(policy, lab, tr, st, cfg)}
    print(k, res[k], flush=True)
Path(f'outputs/s6/e110_{T}.json').write_text(json.dumps(res, indent=1))
