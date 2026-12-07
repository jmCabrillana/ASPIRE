"""E107: META-LEARNED INPUT SUBSPACE. From the one-demo adapters of the meta-train tasks OUTSIDE the validation scenes (E102),
per slot the top-r right singular directions of the stacked task deltas (V S over tasks) = the inputs task deltas read.
On validation-scene tasks fit only B (A fixed to that subspace) from demo 0; score on the other demos.
Controls: A fixed RANDOM (LoRA-FA), full LoRA (E102 scratch)."""
import json, sys, glob, re
from pathlib import Path
sys.path.insert(0, '.')
import numpy as np, torch
from library.tools.wspace import *
VAL = {'KITCHEN_SCENE1', 'KITCHEN_SCENE6', 'LIVING_ROOM_SCENE3', 'STUDY_SCENE1'}
R = int(sys.argv[1]) if len(sys.argv) > 1 else 8
LR = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-4
tr = [t['task'] for t in L90 if t['scene'] not in VAL]
va = [t['task'] for t in L90 if t['scene'] in VAL]
sts = [torch.load(f'library/adapters/s6_task/l90_{t}_d0.pt') for t in tr if Path(f'library/adapters/s6_task/l90_{t}_d0.pt').exists()]
nslot = len(sts[0])
shared, outsp = [], []
for s in range(nslot):
    cols, rows = [], []
    for st in sts:
        a, b = st[s][0].double(), st[s][1].double()
        qa, ra = torch.linalg.qr(a.T)               # a.T = qa ra
        qb, rb = torch.linalg.qr(b)
        u, sv, vt = torch.linalg.svd(rb @ ra.T)     # B A = qb (u sv vt) qa^T
        cols.append((qa @ vt.T) * sv)               # input directions * singular values (in, 8)
    M = torch.cat(cols, 1)
    U, S, _ = torch.linalg.svd(M, full_matrices=False)
    shared.append(U[:, :R].T.float())               # (R, in)
torch.save({'A': shared, 'train_tasks': tr, 'rank': R}, f'library/adapters/s6_shared_A_r{R}.pt')
e102 = json.loads(Path('outputs/s6/e102.json').read_text())
out = Path(f'outputs/s6/e107_r{R}_lr{LR:g}.json'); res = json.loads(out.read_text()) if out.exists() else {}
policy, lab = load()
g = torch.Generator().manual_seed(0)
for t in va:
    e = demos('libero_90', t)
    if len(e) < 2 or str(t) in res: continue
    r = {'frozen': e102[str(t)]['frozen'], 'scratch': e102[str(t)]['demo1']}
    init = [(A, torch.zeros(b.shape[0], R)) for A, (_, b) in zip(shared, sts[0])]
    st = fit(policy, e[:1], init=init, train_A=False, rank=R, lr=LR)
    r['shared_B'] = score(policy, lab, e[1:], st, dict(rank=R))
    rnd = [(torch.randn(R, A.shape[1], generator=g) / A.shape[1] ** 0.5, torch.zeros(b.shape[0], R)) for A, (_, b) in zip(shared, sts[0])]
    st = fit(policy, e[:1], init=rnd, train_A=False, rank=R, lr=LR)
    r['random_B'] = score(policy, lab, e[1:], st, dict(rank=R))
    res[str(t)] = r; print(t, {k: round(v, 3) for k, v in r.items()}, flush=True)
    out.write_text(json.dumps(res, indent=1))
print('MEAN', {k: round(float(np.mean([x[k] for x in res.values()])), 3) for k in ('frozen', 'scratch', 'shared_B', 'random_B')})
