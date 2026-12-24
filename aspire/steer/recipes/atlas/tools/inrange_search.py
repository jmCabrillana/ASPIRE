"""inrange_search.py [B=4] [kinds=mlp,head,mix]: SPARSE AND IN-RANGE unit sets per chunk feature, searched jointly over all 16 expert layers.
Pool: every MLP neuron (push bounded to +-B x its RMS) and every attention head (gain bounded to [0, 3] x its normal output, i.e. a in [-1, 2]).
Bounded matching pursuit on the first-order signatures of sig_all.py (search split), then a bounded least-squares refit.
Verified by forward passes on the EVAL split (n10 files with odd index, chunks 2,4,6: never used by the search), with controls:
 random  = 5 random unit sets of the same size, kind and push (random sign), max |gain| on the feature;
 flip    = all coefficients negated (a real writer must reverse);
 shuffle = same layers and push, coefficients moved to other random units of those layers.
Out: measured/inrange_B<B>.json."""
import sys, os, json, numpy as np, torch; from pathlib import Path
from scipy.optimize import lsq_linear
H = Path(__file__).resolve().parent; A = H.parent; sys.path[:0] = [str(H)]
from sig_all import Core, Units, items_for, feats_t, F, sc, TAG, FK
B = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0; KINDS = (sys.argv[2] if len(sys.argv) > 2 else "mlp,head,mix").split(",")
KS = [int(k) for k in (sys.argv[3] if len(sys.argv) > 3 else "2,4,8").split(",")]
d = np.load(A / "measured" / f"sig_all{TAG}.npz"); RMS = d["RMS"]
E_mlp = (d["S_mlp"] * RMS[None]).reshape(8, -1)                 # command units per 1 RMS push, (8, 32768)
E_head = d["S_head"].reshape(8, -1)                               # command units per +1 head gain, (8, 240)
def pool(kind):
    if kind == "mlp": return E_mlp * B, np.full(E_mlp.shape[1], -1.), np.ones(E_mlp.shape[1]), [("mlp", i // 2048, i % 2048) for i in range(E_mlp.shape[1])]
    if kind == "head": return E_head * 1., np.full(240, -1.), np.full(240, 2.), [("head", i // 15, i % 15) for i in range(240)]
    U, lo, hi, nm = zip(pool("mlp"), pool("head")); return np.concatenate(U, 1), np.concatenate(lo), np.concatenate(hi), nm[0] + nm[1]
def search(U, lo, hi, j, k, g=1.0):
    t = np.zeros(8); t[j] = g; sel = []; r = t.copy(); nrm = (U ** 2).sum(0) + 1e-12
    for _ in range(k):
        c = np.clip((U.T @ r) / nrm, lo, hi); gain = 2 * c * (U.T @ r) - c ** 2 * nrm; gain[sel] = -1
        sel.append(int(np.argmax(gain))); res = lsq_linear(U[:, sel], t, bounds=(lo[sel], hi[sel])); r = t - U[:, sel] @ res.x
    return sel, res.x
def apply(Us, units, coef):
    Us.zero()
    for (kind, L, n), c in zip(units, coef):
        if kind == "mlp": Us.D[L, n] += float(c) * B * float(RMS[L, n])
        else: Us.G[L, n] += float(c)
def measure(C, Us, it, units, coef):
    apply(Us, units, coef); f = feats_t(torch.as_tensor(C.run(it, seed=0))).cuda() / sc; Us.zero(); return f.cpu().numpy()
if __name__ == "__main__":
    C = Core(); Us = Units(C); it = items_for("eval"); print("eval obs", len(it), flush=True); rng = np.random.default_rng(0)
    Us.mx = torch.zeros(16, 2048, device="cuda"); base = feats_t(torch.as_tensor(C.run(it, seed=0))).cuda().cpu().numpy() / sc.cpu().numpy(); out = []
    NAT = (Us.mx.cpu().numpy() / RMS); Us.mx = None                                 # natural max |activation| in RMS units (eval obs)
    for kind in KINDS:
        U, lo, hi, names = pool(kind)
        for j, f in enumerate(F):
            if os.environ.get("ONLY") and f not in os.environ["ONLY"].split(","): continue
            for k in KS:
                sel, c = search(U, lo, hi, j, k); units = [names[i] for i in sel]; pred = U[:, sel] @ c
                dlt = measure(C, Us, it, units, c) - base; m = dlt.mean(0); gain = float(m[j]); xt = float(np.abs(np.delete(m, j)).max())
                cons = float((np.sign(dlt[:, j]) == np.sign(gain)).mean())
                flip = float((measure(C, Us, it, units, -c) - base).mean(0)[j])
                rnd = []
                for _ in range(5):
                    ru = [names[i] for i in rng.choice(len(names), k, replace=False) if True]
                    ru = [(u[0], u[1], u[2]) for u in ru]; rc = np.abs(c) * rng.choice([-1, 1], k)
                    rnd.append(abs(float((measure(C, Us, it, ru, np.clip(rc, -1, 2)) - base).mean(0)[j])))
                sh = [(u[0], u[1], int(rng.integers(2048 if u[0] == "mlp" else 15))) for u in units]
                shuf = float((measure(C, Us, it, sh, c) - base).mean(0)[j])
                push = [round(abs(float(x)) * (B if u[0] == "mlp" else 1), 2) for u, x in zip(units, c)]
                e = dict(feature=f, kind=kind, k=k, B=B, units=[f"{u[0]}.L{u[1]}.{u[2]}" for u in units], coef=[round(float(x), 3) for x in c],
                         push=push, predicted_gain=round(float(pred[j]), 3), gain=round(gain, 3), crosstalk_max=round(xt, 3),
                         crosstalk=[round(float(x), 3) for x in m], consistency=round(cons, 2), flip_gain=round(flip, 3),
                         random_max=round(max(rnd), 3), random_mean=round(float(np.mean(rnd)), 3), shuffle_gain=round(shuf, 3), n_obs=len(it), feats=FK, tag=TAG,
                         natural_max_rms=[round(float(NAT[u[1], u[2]]), 1) if u[0] == "mlp" else None for u in units])
                out.append(e); print(json.dumps(e), flush=True)
    json.dump(out, open(A / "measured" / f"inrange{TAG}_B{B:g}_{'-'.join(KINDS)}_k{'-'.join(map(str, KS))}.json", "w"), indent=1)
