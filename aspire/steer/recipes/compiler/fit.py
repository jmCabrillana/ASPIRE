"""Step 2: fit the circuit's readers on the MLP input (training layouts only; layout 2 held out):
gate_on  (logistic: the program's lever decision), gate_fb (logistic: its feedback decision), hand xy (ridge readout).
All rows are folded with const_row so each reader is ONE weight row (no biases exist in the MLP)."""
import sys, json
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, r2_score
HERE = Path(__file__).parent; L = int(sys.argv[1]) if len(sys.argv) > 1 else 0; TEST = 2
d = torch.load(HERE / f"acts_L{L}.pt"); X = d["X"].float(); R = d["rows"]; n, k, D = X.shape
task = np.array([r["task"] for r in R]); tr = task != TEST
on = np.array([r["on"] for r in R]); fb = np.array([r["fb"] for r in R]); eef = np.array([r["eef"] for r in R])[:, :2]
Xf = X.reshape(-1, D).numpy(); rep = lambda a: np.repeat(a, k, 0)
LATE = int(sys.argv[2]) if len(sys.argv) > 2 else 0      # fit/evaluate only flow steps >= LATE (where the destination is set)
late = (d["step"].reshape(-1).numpy() >= LATE) if "step" in d else np.ones(n * k, bool)
trf = rep(tr) & late
mu = Xf[trf].mean(0); m = mu / np.linalg.norm(mu); p = Xf @ m; const = m / p[trf].mean()
print(f"layer {L}: {n} obs ({tr.sum()} train, {(~tr).sum()} test on layout {TEST}), bias CV {p.std() / p.mean():.3f}")
out = {"layer": L, "const": torch.tensor(const)}
def fold(w, b):
    return torch.tensor(w + b * const, dtype=torch.float32)
for name, y, mask in [("on", on, np.ones(n, bool)), ("fb", fb, np.ones(n, bool))]:
    yf, mf = rep(y), rep(mask)
    clf = LogisticRegression(C=0.05, max_iter=3000).fit(Xf[trf & mf], yf[trf & mf])
    s = Xf @ clf.coef_[0] + clf.intercept_[0]
    te = ~rep(tr) & mf & late
    auc = roc_auc_score(yf[te], s[te]); acc = ((s[te] > 0) == yf[te]).mean()
    sl = np.where(late, s > 0, np.nan).reshape(n, k); agree = (np.nanmean(sl, 1)[~tr & mask] > 0.5) == y[~tr & mask]     # per observation (token vote)
    print(f"gate_{name}: test AUC {auc:.3f}, token acc {acc:.3f}, per-obs {agree.mean():.3f} (pos rate {y[~tr & mask].mean():.2f})")
    out[f"gate_{name}"] = fold(clf.coef_[0], clf.intercept_[0]); out[f"auc_{name}"] = auc
for j, ax in enumerate("xy"):
    rg = Ridge(alpha=10.0).fit(Xf[trf], rep(eef[:, j])[trf])
    pr = rg.predict(Xf); te = ~rep(tr) & late
    err = np.abs(pr[te] - rep(eef[:, j])[te])
    print(f"hand {ax}: test R2 {r2_score(rep(eef[:, j])[te], pr[te]):.3f}, median |err| {np.median(err) * 100:.1f} cm, "
          f"per-obs (token mean) median {np.median(np.abs(np.nanmean(np.where(late, pr, np.nan).reshape(n, k), 1)[~tr] - eef[~tr, j])) * 100:.1f} cm")
    out[f"read_{ax}"] = fold(rg.coef_, rg.intercept_)
out["late"] = LATE; torch.save(out, HERE / f"readers_L{L}{'_late' + str(LATE) if LATE else ''}.pt"); print("saved")
