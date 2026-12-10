"""E126 (idea: GPT-6.2 Astra, consulted 2026-12-10 ~14:05): differential attention-MASS readout of the plate position from the
RoPE'd keys. Its accuracy floor = error of cbar = sum_i softmax(beta s_i) c_i, with s = plate score (logistic on keys) and c_i =
key-decoded plate-centre coordinates (ridge on keys, plate-weighted, target = the plate centre pixel, allowing sub-token offsets).
Then the exact 4-head emulation: reference token r (fixed corner), logits s_i +- eps c_i (r gets logit s_r chosen for p = 1/2),
value u = 1 on r, 0 elsewhere, output (h- - h+)/(2 eps p(1-p)) + c_r. Leave-layout-out, error in table cm."""
import sys; sys.path[:0] = ['.', 'library']
import numpy as np, torch
from sklearn.linear_model import LogisticRegression, Ridge
from steerlib import scene
D = torch.load('outputs/s7/e119.pt'); M = D['meta']
uv = np.array([m['uv'] for m in M]); lay = np.array([m['lay'] for m in M]); N = len(M)
idx = np.arange(64); C = np.stack([255 - ((idx % 8) * 32 + 16), 255 - ((idx // 8) * 32 + 16)], 1).astype(float)
dist = np.linalg.norm(C[None] - uv[:, None], axis=-1); y = (dist < 24).astype(int)
world = lambda p: np.array([scene.backproject(q, 0.9)[:2] for q in p])
groups = sorted(set(lay)); folds = [groups[i::5] for i in range(5)]
for L in (1, 3, 5):
    K = D['K'][L].numpy()
    for beta in (1, 3):
        for eps in (0.02, 0.1):
            est, est4 = np.zeros((N, 2)), np.zeros((N, 2))
            for fo in folds:
                te = np.isin(lay, fo); tr = ~te
                det = LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced').fit(K[tr].reshape(-1, 320), y[tr].reshape(-1))
                w = np.exp(-dist[tr].reshape(-1) ** 2 / (2 * 20 ** 2)) + 1e-3
                reg = Ridge(alpha=10).fit(K[tr].reshape(-1, 320), np.repeat(uv[tr], 64, 0), sample_weight=w)
                s = beta * det.decision_function(K[te].reshape(-1, 320)).reshape(-1, 64)
                c = reg.predict(K[te].reshape(-1, 320)).reshape(-1, 64, 2)
                a = np.exp(s - s.max(1, keepdims=True)); a /= a.sum(1, keepdims=True)
                est[te] = (a[..., None] * c).sum(1)
                # 4-head emulation: reference token = extra logit equal to logsumexp(s) (p = 1/2), value 1
                cr = np.array([128.0, 128.0]); lse = np.log(np.exp(s - s.max(1, keepdims=True)).sum(1)) + s.max(1)
                for ax in (0, 1):
                    h = {}
                    for sg in (1, -1):
                        lg = s + sg * eps * (c[..., ax] - cr[ax])
                        Z = np.exp(lg - lse[:, None]).sum(1) + 1.0
                        h[sg] = 1.0 / Z                     # mass on the reference token
                    est4[te, ax] = (h[-1] - h[1]) / (2 * eps * 0.25) + cr[ax]
            e = np.linalg.norm(world(est) - world(uv), axis=1) * 100
            e4 = np.linalg.norm(world(est4) - world(uv), axis=1) * 100
            print(f'L{L} beta {beta} eps {eps}: cbar median {np.median(e):.1f} p75 {np.percentile(e, 75):.1f} | 4-head mass readout median {np.median(e4):.1f} p75 {np.percentile(e4, 75):.1f}', flush=True)
