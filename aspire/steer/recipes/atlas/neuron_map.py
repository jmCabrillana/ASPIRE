"""neuron_map.py <layer> [phase]: signature of every expert-MLP neuron = how one unit of its activation moves the 8 chunk features
(sig = Jm @ W_down[:, n], Jm = mean feature Jacobian of the knobs, so no forward pass). Then, per feature, a SPARSE neuron set that moves that
feature and holds the other 7 (orthogonal matching pursuit on the signatures), verified by a forward pass on 40 saved observations."""
import sys, json, numpy as np, torch; from pathlib import Path
H = Path(__file__).resolve().parent; S = H.parents[1]; sys.path[:0] = [str(H.parent / "discovery" / "tools"), str(S)]
from votemix_core import Core, ob
L = int(sys.argv[1]); PH = sys.argv[2] if len(sys.argv) > 2 else "reach"; LIB = S / "outputs/libraries/recipes/library/directions"; REC = S / "outputs/compare/discovery/modes/outputs/rec/n10"
STEP = .0095; F = ["x", "y", "z", "rx", "ry", "rz", "grip", "speed"]; CMD = dict(x=.03, y=.03, z=.03, rx=.3, ry=.3, rz=.3, grip=.5, speed=.05); sc = np.array([CMD[f] for f in F])
def feats(a):
    a = torch.as_tensor(a); end = a[..., :3].clamp(-1, 1).sum(1) * STEP; rot = a[:, :10, 3:6].sum(1)
    return torch.cat([end, rot, a[:, :10, 6].mean(1, keepdim=True), a[:, :10, :3].mean(1).norm(dim=1, keepdim=True)], 1).numpy()
C = Core(); items = []
for f in sorted(REC.glob("*.npz")):
    d = {k: v for k, v in np.load(f).items()}
    for i in (1, 6):
        if len(items) < 40: items.append((ob(d, i), str(d["instruction"])))
vec = {"v": None}; mlp = C.xl[L].mlp; Wd = mlp.down_proj.weight.float()
mlp.register_forward_hook(lambda m, i, o: None if vec["v"] is None else o + vec["v"].to(o.dtype))
ST = {}
mlp.down_proj.register_forward_pre_hook(lambda m, a: ST.__setitem__("s", ST.get("s", 0) + a[0].float().pow(2).mean((0, 1)).detach()) or ST.__setitem__("n", ST.get("n", 0) + 1) if ST.get("on") else None)
def run(v): vec["v"] = v; a = C.run(items, seed=0); vec["v"] = None; return feats(a)
K = torch.load(LIB / f"knobs_{PH}_L{L}.pt"); Jm = K["Jm"].float().cuda()                    # (8, 720)
SIG = (Jm @ Wd).cpu().numpy() / sc[:, None]                                                 # (8, 2048): command-units per unit activation
ST["on"] = True; base = run(None); ST["on"] = False; RMS = (ST["s"] / ST["n"]).sqrt().cpu().numpy(); np.save(H / "measured" / f"neuron_rms_L{L}.npy", RMS); out = {"layer": L, "phase": PH, "signature_norm_top": [int(i) for i in np.argsort(-np.linalg.norm(SIG, axis=0))[:20]], "features": {}}
np.save(H / "measured" / f"neuron_signatures_{PH}_L{L}.npy", SIG.astype(np.float32))
for j, f in enumerate(F):
    tgt = np.zeros(8); tgt[j] = 1; sel = []; res = tgt.copy(); rows = {}
    for k in range(1, 33):                                                                   # OMP: add the neuron best aligned with the residual
        cand = np.argsort(-np.abs(SIG.T @ res) / (np.linalg.norm(SIG, axis=0) + 1e-9))
        n = int(next(c for c in cand if c not in sel)); sel.append(n)
        A = SIG[:, sel]; c, *_ = np.linalg.lstsq(A, tgt, rcond=None); res = tgt - A @ c
        if k in (1, 2, 4, 8, 16, 32):
            v = Wd[:, sel] @ torch.tensor(c, dtype=torch.float32, device="cuda"); d = (run(v) - base).mean(0) / sc
            rows[k] = dict(neurons=list(sel), coef=[round(float(x), 2) for x in c], predicted_err=round(float(np.linalg.norm(res)), 3),
                           gain=round(float(d[j]), 3), crosstalk_max=round(float(np.abs(np.delete(d, j)).max()), 3), act_norm=round(float(np.abs(c).max()), 2), act_in_rms=round(float(np.max(np.abs(c) / RMS[sel])), 1))
            print(f, k, rows[k]["gain"], rows[k]["crosstalk_max"], rows[k]["act_in_rms"], sel[:8], flush=True)
    out["features"][f] = rows
json.dump(out, open(H / "measured" / f"neuron_map_{PH}_L{L}.json", "w"), indent=1)
