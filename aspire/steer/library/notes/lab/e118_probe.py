"""E118 analysis: what can a few expert-MLP neurons read? Linear decodability (grouped CV) of the controller's signals from the
expert MLP inputs captured by e118_capture.py: hold flag, tracker delta (plate displacement), eef xy, the teacher's command."""
import sys
import numpy as np
import torch
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, r2_score

D = torch.load('outputs/s7/e118.pt')
R = D['rows']
ep = np.array([r['ep'] for r in R]); lay = np.array([(r['suite'][-4:] == 'swap') * 100 + r['task'] for r in R])
q = np.array([r['grip'][0] for r in R]); hold = ((q > 0.0005) & (q < 0.03)).astype(int)
delta = np.array([r['delta'] for r in R]); eef = np.array([r['eef'] for r in R]); cmd = np.array([r['cmd'] for r in R])
on = np.array([r['lever_on'] for r in R])
kind = np.array([r['kind'] for r in R])
print('rows', len(R), 'hold', hold.mean(), 'lever on', on.mean())
print('delta per layout (cm):')
for l in sorted(set(lay)):
    m = lay == l
    print(' ', l, np.round(delta[m].mean(0) * 100, 1), 'sd', np.round(delta[m].std(0) * 100, 1), 'n', m.sum())


def cv_r2(X, y, groups, mask=None, k=5):
    m = np.ones(len(y), bool) if mask is None else mask
    X, y, g = X[m], y[m], groups[m]
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(min(k, len(set(g)))).split(X, y, g):
        mdl = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(X[tr], y[tr])
        pred[te] = mdl.predict(X[te])
    return r2_score(y, pred, multioutput='raw_values')


def cv_auc(X, y, groups, k=5):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(k).split(X, y, groups):
        p[te] = LogisticRegression(C=0.1, max_iter=2000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, p)


for L, d in D['X'].items():
    for kk in ('last', 'mean'):
        X = d[kk].numpy()
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        swap = lay >= 100
        print(f'L{L} {kk}: hold AUC {cv_auc(X, hold, ep):.3f} | eef xy R2 (by ep) {np.round(cv_r2(X, eef[:, :2], ep), 2)}'
              f' | delta R2 by layout {np.round(cv_r2(X, delta, lay), 2)} by ep {np.round(cv_r2(X, delta, ep), 2)}'
              f' | cmd|on R2 by ep {np.round(cv_r2(X, cmd, ep, on), 2)}', flush=True)
