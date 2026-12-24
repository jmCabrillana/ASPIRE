"""measure_knobs.py <layer>: seed-atlas measurement of the R03 knobs at one expert layer (offline, frozen SmolVLA, 40 saved LIBERO observations).
For each phase x feature: gain on the commanded feature, cross-talk, a random direction of equal norm, and the NEURON map: the knob written as
min-norm activations of the 2048 MLP neurons (v = W_down c), how many neurons carry 90% of it, the top neuron ids, and the effect kept when
only the top 16 / 64 / 256 neurons are written."""
import sys, os, json, numpy as np, torch; from pathlib import Path
H = Path(__file__).resolve().parent; S = H.parents[1]; sys.path[:0] = [str(H.parent / "discovery" / "tools"), str(S)]
from votemix_core import Core, ep, ob
L = int(sys.argv[1]); LIB = S / "outputs/libraries/recipes/library/directions"; REC = S / "outputs/compare/discovery/modes/outputs/rec/n10"
STEP = .0095; F = ["x", "y", "z", "rx", "ry", "rz", "grip", "speed"]; CMD = dict(x=.03, y=.03, z=.03, rx=.3, ry=.3, rz=.3, grip=.5, speed=.05)
def feats(a):
    a = torch.as_tensor(a); end = a[..., :3].clamp(-1, 1).sum(1) * STEP; rot = a[:, :10, 3:6].sum(1)
    return torch.cat([end, rot, a[:, :10, 6].mean(1, keepdim=True), a[:, :10, :3].mean(1).norm(dim=1, keepdim=True)], 1).numpy()
C = Core(); files = sorted(REC.glob("*.npz"))[::1]; items = []
for f in files:
    d = ep("x", 0, 0, root=str(REC)) if False else {k: v for k, v in np.load(f).items()}
    for i in (1, 6):
        if len(items) < 40: items.append((ob(d, i), str(d["instruction"])))
vec = {"v": None}; mlp = C.xl[L].mlp; Wd = mlp.down_proj.weight.float()                      # (720, 2048)
mlp.register_forward_hook(lambda m, i, o: None if vec["v"] is None else o + vec["v"].to(o.dtype))
def run(v): vec["v"] = v; a = C.run(items, seed=0); vec["v"] = None; return feats(a)
base = run(None); g = torch.Generator().manual_seed(L); out = []
Cn = torch.linalg.pinv(Wd)                                                                  # (2048, 720): min-norm neuron activations
for ph in ("reach", "transport", "prerelease"):
    K = torch.load(LIB / f"knobs_{ph}_L{L}.pt"); P = K["P"].float().cuda()
    for j, f in enumerate(F):
        v = P[:, j] * CMD[f]; d = run(v) - base; gain = float(d[:, j].mean() / CMD[f])
        sc = np.array([CMD[k] for k in F]); xt = np.abs(np.delete(d.mean(0) / sc, j)).max()
        r = torch.randn(720, generator=g).cuda(); r = r / r.norm() * v.norm(); dr = run(r) - base
        c = Cn @ v; w = (c.abs() * Wd.norm(dim=0)); o = torch.argsort(w, descending=True); cs = torch.cumsum(w[o] ** 2, 0) / (w ** 2).sum(); k90 = int((cs < .9).sum()) + 1
        keep = {}
        for k in (16, 64, 256):
            idx = o[:k]; vk = Wd[:, idx] @ c[idx]; keep[k] = float((run(vk) - base)[:, j].mean() / CMD[f] / gain) if abs(gain) > 1e-6 else None
        e = dict(id=f"knob.{ph}.L{L}.{f}", site=f"expert.layers[{L}].mlp (output, all 50 action tokens, all flow steps)", kind="write", feature=f, phase=ph,
                 command=CMD[f], gain=round(gain, 3), crosstalk_max=round(float(xt), 3), random_gain=round(float(np.abs(dr[:, j].mean()) / CMD[f]), 3),
                 consistency=round(float((np.sign(d[:, j]) == np.sign(gain)).mean()), 3), neurons_for_90pct=k90,
                 top_neurons=[int(i) for i in o[:12]], kept_top16=keep[16], kept_top64=keep[64], kept_top256=keep[256], source="R03 (E42)", file=f"directions/knobs_{ph}_L{L}.pt")
        out.append(e); print(json.dumps(e), flush=True)
(H / "measured").mkdir(exist_ok=True); json.dump(out, open(H / "measured" / f"knobs_L{L}.json", "w"), indent=1)
