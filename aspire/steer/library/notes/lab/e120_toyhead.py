"""E120: can ONE KV group of a cross-attention layer (3 query heads sharing k, v) READ the plate position? Toy fit on captured
expert-L inputs (agentview tokens' post-RoPE keys K and values V, E119), no full forward: per head h logits = K @ w_h (a constant
query through k_proj) plus a sink logit b_h (a token with zero value), values V @ U (shared, d_v dims), outputs (3 x d_v) -> linear
readout of the plate pixel. Leave-layout-out CV; error in table cm. Compared: values-only readout (1 head, no sink)."""
import sys; sys.path[:0] = ['.', 'library']
import numpy as np, torch
from steerlib import scene
L = int(sys.argv[1]) if len(sys.argv) > 1 else 1
f = 'outputs/s7/e119.pt' if L in (1, 3, 5) else 'outputs/s7/e119_deep.pt'
D = torch.load(f); M = D['meta']
uv = torch.tensor([m['uv'] for m in M]).float(); lay = np.array([m['lay'] for m in M])
K = D['K'][L].float().cuda(); V = D['V'][L].float().cuda(); uv = uv.cuda()
mu, sd = K.mean((0, 1)), K.std((0, 1)) + 1e-3; K = (K - mu) / sd
mv, sv = V.mean((0, 1)), V.std((0, 1)) + 1e-3; V = (V - mv) / sv
world = lambda p: np.array([scene.backproject(q, 0.9)[:2] for q in p])
groups = sorted(set(lay)); folds = [groups[i::5] for i in range(5)]

def fit(tr, te, H=3, dv=4, sink=True, steps=1500):
    torch.manual_seed(0)
    W = torch.nn.Parameter(0.01 * torch.randn(320, H)); b = torch.nn.Parameter(torch.zeros(H))
    U = torch.nn.Parameter(0.01 * torch.randn(320, dv)); R = torch.nn.Linear(H * dv, 2).cuda(); W.data = W.data.cuda(); b.data = b.data.cuda(); U.data = U.data.cuda()
    opt = torch.optim.Adam([W, b, U, *R.parameters()], lr=3e-3, weight_decay=1e-4)
    def fwd(idx):
        lg = torch.einsum('ntd,dh->nht', K[idx], W)                      # (n, H, 64)
        if sink:
            lg = torch.cat([lg, b[None, :, None].expand(len(idx), H, 1)], -1)
        a = lg.softmax(-1)[..., :64]
        o = torch.einsum('nht,ntv->nhv', a, V[idx] @ U).reshape(len(idx), -1)
        return R(o) * 100 + 128
    for s in range(steps):
        loss = ((fwd(tr) - uv[tr]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return fwd(te).cpu().numpy()

for name, kw in (('1 head, no sink', dict(H=1, sink=False)), ('3 heads + sink', dict(H=3)), ('3 heads + sink, dv 8', dict(H=3, dv=8)),
                 ('6 heads + sink', dict(H=6))):
    est = np.zeros((len(M), 2))
    for fo in folds:
        te = np.nonzero(np.isin(lay, fo))[0]; tr = np.nonzero(~np.isin(lay, fo))[0]
        est[te] = fit(torch.tensor(tr).cuda(), torch.tensor(te).cuda(), **kw)
    e = np.linalg.norm(world(est) - world(uv.cpu().numpy()), axis=1) * 100
    print(f'L{L} {name}: plate error cm median {np.median(e):.1f} p75 {np.percentile(e, 75):.1f} p90 {np.percentile(e, 90):.1f}', flush=True)
