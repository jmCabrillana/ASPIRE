"""E117: TASK ARITHMETIC IN PROGRAMMED SPACES (zero-shot composition, paper target 3). Factorial cells (scene x goal) of LIBERO-90:
STUDY_SCENE1/3 x caddy compartment front/left/right (73-75 / 81-83), KITCHEN_SCENE3/9 x {turn on the stove, + put the frying pan
on it} (20, 21 / 44, 45). For a target cell (s, g) without using its demo: x(s', g) (same instruction, other scene), x(s, g')
(same scene, other goal), arithmetic x(s, g') + x(s', g) - x(s', g') (mean over g'). x = the expert-L7 bias vector (E116, fitted
here on demo 0 of each cell) or the association value u (E113; the key is always the target's own closed-form key).
Offline error on the target's demos 1-2 (same demos as 'own', its fitted program)."""
import json, sys
from pathlib import Path
sys.path[:0] = ['.', 'library']
import numpy as np, torch
from library.tools.wspace import *
from steerlib.wprog import Vec, Assoc, key_for, ODD

GRIDS = [({'S1': {'front': 73, 'left': 74, 'right': 75}, 'S3': {'front': 81, 'left': 82, 'right': 83}}),
         ({'K3': {'on': 20, 'pan': 21}, 'K9': {'on': 44, 'pan': 45}})]
R = torch.load('outputs/s6/e113_values.pt'); keys = torch.load('outputs/s6/e112_keys2.pt')
policy, lab = load()
vp = Path('outputs/s6/e117_vecs.pt'); V = torch.load(vp) if vp.exists() else {}
for g in GRIDS:
    for row in g.values():
        for t in row.values():
            if t not in V:
                V[t] = Vec(policy, [7]).fit(demos('libero_90', t)[:1]).v[7].detach().cpu(); torch.save(V, vp)
U = {t: torch.cat([R[t]['u'][L] for L in ODD]) for t in R}
res = {}


def run(kind, t, x):
    D = demos('libero_90', t)[1:]
    if x is None:
        return score(policy, lab, D)
    if kind == 'vec':
        with Vec(policy, [7], {7: x}):
            return score(policy, lab, D)
    k = key_for(keys, R[t]['kbar'], mode='all')
    with Assoc(policy, k, {L: x[i * 320:(i + 1) * 320] for i, L in enumerate(ODD)}):
        return score(policy, lab, D)


for g in GRIDS:
    scenes = list(g)
    for s in scenes:
        s2 = [x for x in scenes if x != s][0]
        for goal, t in g[s].items():
            r = {'frozen': run('vec', t, None)}
            others = [x for x in g[s] if x != goal]
            for kind, X in (('vec', V), ('assoc', U)):
                r[kind + '_own'] = run(kind, t, X[t])
                r[kind + '_samegoal_otherscene'] = run(kind, t, X[g[s2][goal]])
                r[kind + '_samescene_othergoal'] = float(np.mean([run(kind, t, X[g[s][o]]) for o in others]))
                arith = torch.stack([X[g[s][o]] + X[g[s2][goal]] - X[g[s2][o]] for o in others]).mean(0)
                r[kind + '_arith'] = run(kind, t, arith)
            res[t] = r
            print(t, s, goal, {k: round(v, 3) for k, v in r.items()}, flush=True)
            Path('outputs/s6/e117.json').write_text(json.dumps(res, indent=1))
ks = list(next(iter(res.values())))
print('MEAN', {k: round(float(np.mean([v[k] for v in res.values()])), 3) for k in ks})
