"""E119 analysis: plate-token detection from expert-L{1,3,5} key inputs; token grid position from value inputs."""
import numpy as np, torch
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, r2_score
D = torch.load('outputs/s7/e119.pt'); M = D['meta']
uv = np.array([m['uv'] for m in M]); lay = np.array([m['lay'] for m in M]); ep = np.array([m['ep'] for m in M])
idx = np.arange(64)
def centres(mapping):
    r, c = idx // 8, idx % 8
    if mapping == 'rot':      # token (r, c) of the 180-rotated image -> raw pixel centre
        return np.stack([255 - (c * 32 + 16), 255 - (r * 32 + 16)], 1)
    if mapping == 'raw':
        return np.stack([c * 32 + 16, r * 32 + 16], 1)
    if mapping == 'rotT':
        return np.stack([255 - (r * 32 + 16), 255 - (c * 32 + 16)], 1)
for L in D['K']:
    Kx = D['K'][L].numpy(); Vx = D['V'][L].numpy()                # (N, 64, 320)
    N = len(Kx)
    # (b) position from values / keys, CV by episode
    for name, A in (('V', Vx), ('K', Kx)):
        X = A.reshape(N * 64, -1); y = np.tile(np.stack([idx // 8, idx % 8], 1), (N, 1)); g = np.repeat(ep, 64)
        pred = np.zeros(y.shape)
        for tr, te in GroupKFold(5).split(X, y, g):
            pred[te] = RidgeCV(alphas=np.logspace(-1, 4, 11)).fit(X[tr], y[tr]).predict(X[te])
        print(f'L{L} {name}: token row/col R2', np.round(r2_score(y, pred, multioutput="raw_values"), 3), flush=True)
    for mapping in ('rot', 'raw', 'rotT'):
        C = centres(mapping)
        dist = np.linalg.norm(C[None] - uv[:, None], axis=-1)          # (N, 64)
        lab_ = (dist < 24).astype(int)
        X = Kx.reshape(N * 64, -1); y = lab_.reshape(-1); g = np.repeat(lay, 64)
        p = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, g):
            p[te] = LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced').fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        # per frame: is the argmax token within 40 px of the plate?
        P = p.reshape(N, 64); hit = (dist[np.arange(N), P.argmax(1)] < 40).mean()
        print(f'L{L} plate-token from K [{mapping}] AUC {roc_auc_score(y, p):.3f} pos-rate {y.mean():.3f} argmax-hit {hit:.2f}', flush=True)
