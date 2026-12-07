"""E104: anatomy of one-demo task deltas (E102 adapters, expert q/v rank 8, 16 layers x {q,v} = 32 slots).
Per-layer norm profile, effective rank per slot, cross-task cosine (same scene vs other scene), PCA spectrum over tasks."""
import json, sys, glob, re
sys.path.insert(0, '.')
import numpy as np, torch
from library.tools.wspace import SCENE, INSTR
fs = sorted(glob.glob('library/adapters/s6_task/l90_*_d0.pt'), key=lambda f: int(re.findall(r'l90_(\d+)_', f)[0]))
tasks = [int(re.findall(r'l90_(\d+)_', f)[0]) for f in fs]
D = []; prof = []; erank = []
for f in fs:
    st = torch.load(f)
    prof.append([]); er = []
    for a, b in st:   # singular values of B A from the small factors: svd(R_B R_A^T) with QR of B and A^T
        rb = torch.linalg.qr(b.double())[1]; ra = torch.linalg.qr(a.double().T)[1]
        s = torch.linalg.svdvals(rb @ ra.T); prof[-1].append(float(s.norm()))
        p = s / s.sum(); er.append(float(torch.exp(-(p * torch.log(p + 1e-12)).sum())))
    erank.append(er)
    D.append(st)
prof = np.array(prof); erank = np.array(erank)
# Gram matrix of the dense deltas without materialising them: <B1A1, B2A2> = tr((B1^T B2)(A2 A1^T))
n = len(D); G = torch.zeros(n, n, dtype=torch.float64)
for i in range(n):
    for j in range(i + 1):
        g = sum(float(((b1.double().T @ b2.double()) * (a2.double() @ a1.double().T)).sum()) for (a1, b1), (a2, b2) in zip(D[i], D[j]))
        G[i, j] = G[j, i] = g
print('n tasks', len(tasks))
nl = prof.shape[1] // 2
print('norm by layer (q, v), mean over tasks:')
for l in range(nl):
    print(f'  L{l:2d} q {prof[:, 2*l].mean():.3f} v {prof[:, 2*l+1].mean():.3f}   erank q {erank[:, 2*l].mean():.2f} v {erank[:, 2*l+1].mean():.2f}')
nr = G.diag().sqrt(); C = (G / nr[:, None] / nr[None, :]).numpy()
same = [C[i, j] for i in range(len(tasks)) for j in range(i) if SCENE[tasks[i]] == SCENE[tasks[j]]]
diff = [C[i, j] for i in range(len(tasks)) for j in range(i) if SCENE[tasks[i]] != SCENE[tasks[j]]]
print(f'cosine same scene {np.mean(same):.3f} (n {len(same)}), other scene {np.mean(diff):.3f} (n {len(diff)})')
H = torch.eye(n, dtype=torch.float64) - 1.0 / n
mnorm = float(G.sum().sqrt() / n)
print('cos(task, mean delta): ', float((G.sum(1) / n / mnorm / nr).mean()), ' ||mean||/mean||d||', mnorm / float(nr.mean()))
ev = torch.linalg.eigvalsh(H @ G @ H).flip(0).clamp(min=0); ev = ev / ev.sum()
print('PCA (centred) variance explained, first 10:', np.round(ev[:10].numpy(), 3), 'cum5', float(ev[:5].sum()), 'cum20', float(ev[:20].sum()))
json.dump({'tasks': tasks, 'profile_mean': prof.mean(0).tolist(), 'erank_mean': erank.mean(0).tolist(), 'cos_same': float(np.mean(same)),
           'cos_diff': float(np.mean(diff)), 'pca_ev': ev[:30].tolist(), 'cos': C.tolist()}, open('outputs/s6/e104.json', 'w'), indent=1)
