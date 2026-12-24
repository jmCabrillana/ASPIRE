"""grip_decision.py: open problem 2 (where is the gripper cleanly writable?). Hypothesis: the gripper is a saturated two-mode output, so
first-order writers exist only near the decision. 1) Run the frozen model on every saved chunk (n10 + frozen object_swap/5 eps 0-5) and keep
DECISION chunks: the predicted grip over the first 10 steps is mixed (|mean| < 0.7, i.e. the chunk switches). 2) Autograd signatures of
all expert neurons and heads on half of them (split by episode file), 3) bounded (<= B RMS) sparse search for grip, verified on the other half
with flip / random / shuffle controls, and compared with the same set applied on SATURATED chunks (|mean| > 0.95).
Out: measured/grip_decision.json."""
import sys, os, json, numpy as np, torch; from pathlib import Path
H = Path(__file__).resolve().parent; A = H.parent; S = A.parents[1]; sys.path[:0] = [str(H)]
import sig_all as SA
from sig_all import Core, Units, feats_t, F, sc, ob
import inrange_search as IS
B = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0; IS.B = B
roots = [S / "outputs/rec/n10", S / "outputs/programs/frozen/libero_object_swap__5"]
C = Core(); U = Units(C); its, grp = [], []
for r in roots:
    for k, f in enumerate(sorted(r.glob("*.npz"))):
        d = {x: v for x, v in np.load(f).items()}
        for i in range(len(d["t"])): its.append((ob(d, i), str(d["instruction"]))); grp.append(k % 2)
grp = np.array(grp); a = C.run(its, seed=0); g10 = a[:, :10, 6].mean(1)
dec = np.abs(g10) < .7; sat = np.abs(g10) > .95
print("chunks", len(its), "decision", int(dec.sum()), "saturated", int(sat.sum()), flush=True)
srch = [its[i] for i in np.where(dec & (grp == 0))[0]]; ev = [its[i] for i in np.where(dec & (grp == 1))[0]]
evs = [its[i] for i in np.where(sat & (grp == 1))[0]][:60]
SM = torch.zeros(8, 16, 2048, device="cuda"); SH = torch.zeros(8, 16, 15, device="cuda"); n = 0
U.rms = torch.zeros(16, 2048, device="cuda"); U.cnt = torch.zeros(16, device="cuda")
for i in range(0, len(srch), 8):
    b = srch[i:i + 8]; U.D = torch.zeros(16, 2048, device="cuda", requires_grad=True); U.G = torch.zeros(16, 15, device="cuda", requires_grad=True)
    fe = feats_t(C.run(b, seed=0, bs=8, grad=True).float()).mean(0) / sc
    for j in range(8):
        gD, gG = torch.autograd.grad(fe[j], [U.D, U.G], retain_graph=j < 7); SM[j] += gD * len(b); SH[j] += gG * len(b)
    n += len(b)
RMS = (U.rms / U.cnt[:, None]).sqrt().cpu().numpy(); U.rms = None; U.zero()
IS.RMS = RMS; IS.E_mlp = ((SM / n).cpu().numpy() * RMS[None]).reshape(8, -1); IS.E_head = (SH / n).cpu().numpy().reshape(8, -1)
base = feats_t(torch.as_tensor(C.run(ev, seed=0))).numpy() / sc.cpu().numpy(); bases = feats_t(torch.as_tensor(C.run(evs, seed=0))).numpy() / sc.cpu().numpy()
rng = np.random.default_rng(1); out = []
for kind in ("mlp", "head"):
    Up, lo, hi, names = IS.pool(kind); j = F.index("grip")
    for k in (4, 8, 16):
        sel, c = IS.search(Up, lo, hi, j, k); units = [names[i] for i in sel]
        m = (IS.measure(C, U, ev, units, c) - base).mean(0); fl = (IS.measure(C, U, ev, units, -c) - base).mean(0)[j]
        ms = (IS.measure(C, U, evs, units, c) - bases).mean(0)[j]
        rnd = [abs((IS.measure(C, U, ev, [names[i] for i in rng.choice(len(names), k, replace=False)], np.abs(c) * rng.choice([-1, 1], k)) - base).mean(0)[j]) for _ in range(5)]
        sh = [(u[0], u[1], int(rng.integers(2048 if u[0] == "mlp" else 15))) for u in units]; shf = (IS.measure(C, U, ev, sh, c) - base).mean(0)[j]
        e = dict(feature="grip", kind=kind, k=k, B=B, units=[f"{u[0]}.L{u[1]}.{u[2]}" for u in units], coef=[round(float(x), 3) for x in c],
                 gain_decision=round(float(m[j]), 3), crosstalk=[round(float(x), 3) for x in m], flip=round(float(fl), 3), gain_saturated=round(float(ms), 3),
                 random_max=round(float(max(rnd)), 3), shuffle=round(float(shf), 3), n_search=len(srch), n_eval=len(ev), n_sat=len(evs))
        out.append(e); print(json.dumps(e), flush=True)
json.dump(out, open(A / "measured" / f"grip_decision_B{B:g}.json", "w"), indent=1)
