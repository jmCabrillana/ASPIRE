"""E114: WHICH PART OF A v8 ADAPTER CARRIES THE TASK? Ablations of the trained adapter (outputs/adapt/s6_v8/<task>/a0.pt, demo 0
+ replays) applied as dense per-slot deltas dW = 2 B A through hooks, offline error on the task's held-out demos 1-2:
full | q only | v only | odd (cross-attention) layers | even (self-attention) layers | odd-layer v restricted to the prefix tokens
it rewrites: both cameras / agentview / wrist / language / state | every slot truncated to rank 1 / 2 | single layers L15, L1.
The smallest condition that keeps the effect is the target for a programmed edit."""
import json, sys
from pathlib import Path
sys.path[:0] = ['.', 'library']
import numpy as np, torch
from library.tools.wspace import *
from steer.hooks import layers

TASKS = [int(x) for x in sys.argv[1].split(',')]
policy, lab = load(); E = layers(policy, 'expert'); dev = next(policy.policy.parameters()).device
SEG = {'img': slice(0, 128), 'agent': slice(0, 64), 'wrist': slice(64, 128), 'lang': slice(128, 176), 'state': slice(176, 177)}
out = Path('outputs/s6/e114.json'); res = json.loads(out.read_text()) if out.exists() else {}


def deltas(st, rank=None):
    D = []
    for a, b in st:
        d = 2.0 * (b.float() @ a.float())
        if rank:
            U, S, Vh = torch.linalg.svd(d, full_matrices=False); d = (U[:, :rank] * S[:rank]) @ Vh[:rank]
        D.append(d.to(dev))
    return D


def run(D, keep, seg=None):
    hs = []
    for i, d in enumerate(D):
        L, kind = i // 2, ('q_proj', 'v_proj')[i % 2]
        if not keep(L, kind): continue
        def h(m, inp, o, d=d, L=L, kind=kind):
            x = inp[0].float(); add = x @ d.T
            if seg is not None and kind == 'v_proj' and L % 2 == 1:
                msk = torch.zeros(x.shape[1], 1, device=dev); msk[SEG[seg]] = 1; add = add * msk
            return o + add.to(o.dtype)
        hs.append(getattr(E[L].self_attn, kind).register_forward_hook(h))
    return hs


for t in TASKS:
    if str(t) in res: continue
    p = Path(f'outputs/adapt/s6_v8/libero_90__{t}/a0.pt')
    if not p.exists(): continue
    st = torch.load(p); D = demos('libero_90', t)[1:]
    if not D: continue
    r = {'frozen': score(policy, lab, D)}
    conds = {'full': (lambda L, k: True, None, None), 'q': (lambda L, k: k == 'q_proj', None, None),
             'v': (lambda L, k: k == 'v_proj', None, None), 'odd': (lambda L, k: L % 2 == 1, None, None),
             'even': (lambda L, k: L % 2 == 0, None, None), 'oddv': (lambda L, k: L % 2 == 1 and k == 'v_proj', None, None),
             'rank1': (lambda L, k: True, None, 1), 'rank2': (lambda L, k: True, None, 2),
             'L15': (lambda L, k: L == 15, None, None), 'L1': (lambda L, k: L == 1, None, None)}
    for s in SEG:
        conds['oddv_' + s] = (lambda L, k: L % 2 == 1 and k == 'v_proj', s, None)
    for name, (keep, seg, rk) in conds.items():
        hs = run(deltas(st, rk), keep, seg)
        try:
            r[name] = score(policy, lab, D)
        finally:
            for h in hs: h.remove()
    res[str(t)] = r; out.write_text(json.dumps(res, indent=1))
    print(t, {k: round(v, 3) for k, v in r.items()}, flush=True)
if res:
    ks = list(next(iter(res.values())).keys())
    print('MEAN', {k: round(float(np.mean([v[k] for v in res.values()])), 3) for k in ks})
