"""E123b: is the hand-to-plate error (goal - eef, xy) linearly readable in the expert MLP inputs while holding? Leave-layout-out R2,
in cm; swap layouts reported separately; baseline = proprio-only (eef) regression."""
import numpy as np, torch
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
D = torch.load('outputs/s7/e118.pt'); R = D['rows']
lay = np.array([(r['suite'][-4:] == 'swap') * 100 + r['task'] for r in R])
delta = np.array([r['delta'] for r in R]); med = {l: np.median(delta[lay == l], 0) for l in set(lay)}
eef = np.array([r['eef'] for r in R]); place = np.array([r['place'] for r in R])
goal = place[:, :2] + np.array([med[l] for l in lay])
q = np.array([r['grip'][0] for r in R]); hold = (q > 0.0005) & (q < 0.03)
err = (goal - eef[:, :2]) * 100
m = hold & (eef[:, 2] - place[:, 2] > -0.05)
for L, Xd in D['X'].items():
    for kk in ('last', 'mean'):
        X = Xd[kk].numpy(); X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        pred = np.full(err.shape, np.nan); pe = np.full(err.shape, np.nan)
        for g in sorted(set(lay[m])):
            tr = m & (lay != g); te = m & (lay == g)
            pred[te] = RidgeCV(alphas=np.logspace(0, 5, 11)).fit(X[tr], err[tr]).predict(X[te])
            pe[te] = RidgeCV().fit(eef[tr], err[tr]).predict(eef[te])
        sw = m & (lay >= 100)
        mae = np.abs(pred[sw] - err[sw]).mean(0)
        print(f'L{L} {kk}: R2 all {np.round(r2_score(err[m], pred[m], multioutput="raw_values"), 2)} swap {np.round(r2_score(err[sw], pred[sw], multioutput="raw_values"), 2)}'
              f' MAE swap cm {mae.round(1)} | proprio-only swap R2 {np.round(r2_score(err[sw], pe[sw], multioutput="raw_values"), 2)}', flush=True)
