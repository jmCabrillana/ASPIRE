"""E119b: offline simulation of the programmed head: attention = softmax(beta * detector logit) over the 64 agentview tokens,
value = position decoded linearly from the value input; estimate vs true plate pixel, in table cm (backprojected)."""
import sys; sys.path[:0] = ['.', 'library']
import numpy as np, torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from steerlib import scene
D = torch.load('outputs/s7/e119.pt'); M = D['meta']
uv = np.array([m['uv'] for m in M]); lay = np.array([m['lay'] for m in M]); N = len(M)
idx = np.arange(64); C = np.stack([255 - ((idx % 8) * 32 + 16), 255 - ((idx // 8) * 32 + 16)], 1).astype(float)
dist = np.linalg.norm(C[None] - uv[:, None], axis=-1); y = (dist < 24).astype(int)
Z = 0.9
def world(p):
    return np.array([scene.backproject(q, Z)[:2] for q in p])
L = int(sys.argv[1]) if len(sys.argv) > 1 else 1
K = D['K'][L].numpy(); V = D['V'][L].numpy()
for beta in (1, 2, 4, 8):
    est_v = np.zeros((N, 2)); est_c = np.zeros((N, 2))
    for tr, te in GroupKFold(5).split(K, y, lay):
        det = LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced').fit(K[tr].reshape(-1, 320), y[tr].reshape(-1))
        pos = Ridge(alpha=10).fit(V[tr].reshape(-1, 320), np.tile(C, (len(tr), 1)))
        s = det.decision_function(K[te].reshape(-1, 320)).reshape(len(te), 64)
        a = np.exp(beta * (s - s.max(1, keepdims=True))); a /= a.sum(1, keepdims=True)
        P = pos.predict(V[te].reshape(-1, 320)).reshape(len(te), 64, 2)
        est_v[te] = (a[..., None] * P).sum(1); est_c[te] = a @ C
    ev = np.linalg.norm(world(est_v) - world(uv), axis=1) * 100; ec = np.linalg.norm(world(est_c) - world(uv), axis=1) * 100
    print(f'L{L} beta {beta}: plate error cm, decoded values median {np.median(ev):.1f} p90 {np.percentile(ev, 90):.1f} | '
          f'true token centres median {np.median(ec):.1f} p90 {np.percentile(ec, 90):.1f}')
    for l in sorted(set(lay)):
        m = lay == l
        if beta == 4: print('   layout', l, 'median err', round(float(np.median(ev[m])), 1), 'bias', np.round((world(est_v[m]) - world(uv[m])).mean(0) * 100, 1))
