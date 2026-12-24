"""readers.py: open problem 3 (which FEW units read task facts). Frozen model on every saved chunk (n10 + frozen object_swap/5 eps 0-5);
per expert MLP neuron, its activation averaged over the 50 action tokens and 10 flow steps. Labels from proprioception only:
 holding = gripper finger qpos in (0.004, 0.034) (closed on something; fully shut = empty, ~0.039 = open), from the saved observation;
 high    = hand above 0.15 m (eef z).
Single-neuron AUROC on the SEARCH files (even index), the best neurons re-scored on the EVAL files (odd index); null = AUROC of 200 random
neurons on eval, and the same top neurons with labels shuffled within file. Out: measured/readers.json."""
import sys, json, numpy as np, torch; from pathlib import Path
H = Path(__file__).resolve().parent; A = H.parent; S = A.parents[1]; sys.path[:0] = [str(H)]
from sig_all import Core, ob
from sklearn.metrics import roc_auc_score
roots = [S / "outputs/rec/n10", S / "outputs/programs/frozen/libero_object_swap__5"]
C = Core(); acc = {}
for L, lay in enumerate(C.xl):
    lay.mlp.down_proj.register_forward_pre_hook(lambda m, a, L=L: acc.setdefault(L, []).append(a[0].detach().float().mean(1)))
its, grp, fid, hold, high = [], [], [], [], []
for r in roots:
    for k, f in enumerate(sorted(r.glob("*.npz"))):
        d = {x: v for x, v in np.load(f).items()}
        for i in range(len(d["t"])):
            its.append((ob(d, i), str(d["instruction"]))); grp.append(k % 2); fid.append(f"{r.name}/{f.name}")
            q = float(d["robot0_gripper_qpos"][i][0]); hold.append(.004 < q < .034); high.append(float(d["robot0_eef_pos"][i][2]) > .15)
X = []
for i in range(0, len(its), 16):
    acc.clear(); C.run(its[i:i + 16], seed=0, bs=16)
    X.append(torch.stack([torch.stack(acc[L]).mean(0) for L in range(16)], 1).cpu().numpy())   # (b, 16, 2048), mean over flow steps
X = np.concatenate(X).reshape(len(its), -1); grp = np.array(grp); fid = np.array(fid); rng = np.random.default_rng(0); out = {}
for name, y in (("holding", np.array(hold)), ("high", np.array(high))):
    s, e = grp == 0, grp == 1
    if y[s].all() or not y[s].any() or y[e].all() or not y[e].any(): out[name] = "label constant"; continue
    au = np.array([roc_auc_score(y[s], X[s, j]) for j in range(X.shape[1])]); top = np.argsort(-np.abs(au - .5))[:10]
    ev = [dict(unit=f"mlp.L{j // 2048}.{j % 2048}", auroc_search=round(float(au[j]), 3), auroc_eval=round(float(roc_auc_score(y[e], X[e, j])), 3)) for j in top]
    null = [abs(roc_auc_score(y[e], X[e, j]) - .5) for j in rng.choice(X.shape[1], 200, replace=False)]
    ys = y.copy()
    for f in np.unique(fid): m = fid == f; ys[m] = rng.permutation(ys[m])
    shuf = [round(float(roc_auc_score(ys[e], X[e, int(u['unit'].split('.')[1][1:]) * 2048 + int(u['unit'].split('.')[2])])), 3) for u in ev[:3]]
    out[name] = dict(n_pos=int(y.sum()), n=int(len(y)), n_eval=int(e.sum()), top=ev, random_neuron_eval_absdev_p95=round(float(np.percentile(null, 95)), 3), shuffled_label_auroc_top3=shuf)
    print(name, json.dumps(out[name])[:900], flush=True)
json.dump(out, open(A / "measured" / "readers.json", "w"), indent=1)
