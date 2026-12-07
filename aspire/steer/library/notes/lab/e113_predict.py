"""E113 part 2: ZERO-SHOT WEIGHT PROGRAMMING. A new task's edit = its own closed-form key (from the instruction, E112) + a value u
PREDICTED from the values of other tasks (no demo, no episode). Predictors (input: the instruction's mean word value kbar at the 8
odd layers, normalised): mean u, nearest neighbour (cosine), softmax-weighted kNN, ridge regression kbar -> u.
Splits: leave-scene-out (the 4 validation scenes of E103: new scenes) and leave-task-out within its scene (new goal, known scene).
Offline error on ALL the task's demos (zero-shot: none was used) vs frozen; reference = its own one-demo value (demos 1-2).
Also the structure of the values: spectrum of U (tasks x 2560), cosine by shared verb / object."""
import json, sys
from pathlib import Path
sys.path[:0] = ['.', 'library']
import numpy as np, torch
from library.tools.wspace import *
from steerlib.wprog import Assoc, key_for, ODD

VAL = {'KITCHEN_SCENE1', 'KITCHEN_SCENE6', 'LIVING_ROOM_SCENE3', 'STUDY_SCENE1'}
R = torch.load('outputs/s6/e113_values.pt')
keys = torch.load('outputs/s6/e112_keys2.pt')
T = sorted(R)
X = torch.stack([torch.cat([R[t]['kbar'][L] / R[t]['kbar'][L].norm() for L in ODD]) for t in T]).double()
U = torch.stack([torch.cat([R[t]['u'][L] for L in ODD]) for t in T]).double()
res = {'n': len(T)}
# structure
Uc = U - U.mean(0)
s = torch.linalg.svdvals(Uc) ** 2
res['spectrum_top5_frac'] = float(s[:5].sum() / s.sum()); res['spectrum_top20_frac'] = float(s[:20].sum() / s.sum())
cos = torch.nn.functional.normalize(U, dim=1) @ torch.nn.functional.normalize(U, dim=1).T
verb = {t: INSTR[t].split()[0] for t in T}
same_v = [float(cos[i, j]) for i in range(len(T)) for j in range(i) if verb[T[i]] == verb[T[j]]]
diff_v = [float(cos[i, j]) for i in range(len(T)) for j in range(i) if verb[T[i]] != verb[T[j]]]
same_s = [float(cos[i, j]) for i in range(len(T)) for j in range(i) if SCENE[T[i]] == SCENE[T[j]]]
res['cos'] = {'mean_to_mean': float((torch.nn.functional.normalize(U, dim=1) @ torch.nn.functional.normalize(U.mean(0), dim=0)).mean()),
              'same_verb': np.mean(same_v), 'diff_verb': np.mean(diff_v), 'same_scene': np.mean(same_s)}
print(res, flush=True)


def predict(tr, te, how, lam=1.0):
    Xtr, Utr = X[tr], U[tr]
    if how == 'mean':
        return Utr.mean(0).expand(len(te), -1)
    S = torch.nn.functional.normalize(X[te], dim=1) @ torch.nn.functional.normalize(Xtr, dim=1).T
    if how == 'nn':
        return Utr[S.argmax(1)]
    if how == 'knn':
        w = torch.softmax(S / 0.02, 1)
        return w @ Utr
    if how == 'ridge':
        mx, mu = Xtr.mean(0), Utr.mean(0)
        A = Xtr - mx
        G = A @ A.T
        W = A.T @ torch.linalg.solve(G + lam * G.diag().mean() * torch.eye(len(G), dtype=G.dtype), Utr - mu)
        return mu + (X[te] - mx) @ W
    raise ValueError(how)


policy, lab = load()
out = Path('outputs/s6/e113_predict.json')
res['splits'] = {}
idx = {t: i for i, t in enumerate(T)}
for split in ('scene', 'task'):
    rows = {}
    for t in T:
        if split == 'scene' and SCENE[t] not in VAL: continue
        if split == 'task' and SCENE[t] in VAL: continue
        tr = [idx[b] for b in T if (SCENE[b] not in VAL if split == 'scene' else (b != t and SCENE[b] == SCENE[t]))]
        if not tr: continue
        D = demos('libero_90', t)
        r = {'frozen_all': score(policy, lab, D), 'own_heldout': R[t].get('heldout'), 'frozen_heldout': R[t].get('frozen')}
        k = key_for(keys, R[t]['kbar'], mode='all')
        for how in ('mean', 'nn', 'knn', 'ridge'):
            u = predict(tr, [idx[t]], how)[0].float()
            uu = {L: u[i * 320:(i + 1) * 320] for i, L in enumerate(ODD)}
            with Assoc(policy, k, uu):
                r[how] = score(policy, lab, D)
        rows[t] = r
        print(split, t, {a: round(b, 3) for a, b in r.items() if b is not None}, flush=True)
    m = {h: float(np.mean([r[h] for r in rows.values()])) for h in ('frozen_all', 'mean', 'nn', 'knn', 'ridge')}
    res['splits'][split] = {'rows': rows, 'mean': m}
    print('MEAN', split, m, flush=True)
    out.write_text(json.dumps(res, indent=1, default=float))
