"""E123: is 'holding the object over the (moved) plate' linearly readable in the expert MLP inputs (E118 captures)?
Label (holding chunks only): over = |eef_xy - goal_xy| < R_IN, away = > R_OUT, goal = reference place + layout-median tracked delta.
Leave-layout-out AUC per layer; also restricted to swap layouts (where proprio cannot tell)."""
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
D = torch.load('outputs/s7/e118.pt'); R = D['rows']
lay = np.array([(r['suite'][-4:] == 'swap') * 100 + r['task'] for r in R])
delta = np.array([r['delta'] for r in R]); med = {l: np.median(delta[lay == l], 0) for l in set(lay)}
eef = np.array([r['eef'] for r in R]); place = np.array([r['place'] for r in R])
goal = place[:, :2] + np.array([med[l] for l in lay])
q = np.array([r['grip'][0] for r in R]); hold = (q > 0.0005) & (q < 0.03)
d = np.linalg.norm(eef[:, :2] - goal, axis=1); dz = eef[:, 2] - place[:, 2]
for R_IN, R_OUT in ((0.04, 0.08), (0.06, 0.12)):
    m = hold & ((d < R_IN) | (d > R_OUT)) & (dz > -0.05)
    y = (d < R_IN).astype(int)
    print(f'R_IN {R_IN}: n {m.sum()} pos {y[m].mean():.2f}; swap-layout pos {y[m & (lay >= 100)].sum()}')
    for L, Xd in D['X'].items():
        X = Xd['last'].numpy(); X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        p = np.full(len(R), np.nan)
        groups = sorted(set(lay[m]))
        for g in groups:
            tr = m & (lay != g); te = m & (lay == g)
            if len(set(y[tr])) < 2: continue
            p[te] = LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced').fit(X[tr], y[tr]).decision_function(X[te])
        ok = m & ~np.isnan(p)
        sw = ok & (lay >= 100)
        print(f'  L{L}: AUC all {roc_auc_score(y[ok], p[ok]):.3f} | swap layouts {roc_auc_score(y[sw], p[sw]):.3f}'
              f' | proprio-only baseline (swap) {roc_auc_score(y[sw], -np.linalg.norm(eef[sw, :2] - place[sw, :2], axis=1)):.3f}', flush=True)
