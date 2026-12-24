"""crossdomain.py: are the named in-range writers a property of the network or of the scene? Applies the sets of section A (found on
libero_spatial n10 observations, pushes in n10 RMS) unchanged to the frozen object_swap/5 EVAL chunks (eps 1,3,5; floor scene, other objects),
e42 features, with the same random-set control. Out: measured/crossdomain.json."""
import os, json, numpy as np, torch; from pathlib import Path
os.environ.update(SIG_REC=str(Path(__file__).resolve().parents[3] / "outputs/programs/frozen/libero_object_swap__5"), SIG_ALLCHUNKS="1", SIG_FEATS="e42")
import sig_all as SA
from sig_all import Core, Units, items_for, feats_t, F, sc
A = Path(__file__).resolve().parents[1]; RMS = np.load(A / "measured" / "sig_all.npz")["RMS"]
C = Core(); U = Units(C); it = items_for("eval"); rng = np.random.default_rng(2)
def run(units, coef):
    U.zero()
    for u, c in zip(units, coef):
        k, L, n = u.split("."); L = int(L[1:]); n = int(n); U.D[L, n] += c * 4 * float(RMS[L, n])
    f = feats_t(torch.as_tensor(C.run(it, seed=0))).numpy() / sc.cpu().numpy(); U.zero(); return f
base = run([], []); out = []
for e in json.load(open(A / "new_entries.json")):
    if not (e["id"].startswith("write.inrange.") and e["id"].count(".") == 3 and "swapfloor" not in e["id"] and "grip" not in e["id"]): continue
    f = e["id"].split(".")[2]; j = F.index(f); d = (run(e["units"], e["coef"]) - base).mean(0)
    rnd = [abs((run([f"mlp.L{rng.integers(16)}.{rng.integers(2048)}" for _ in e["units"]], np.abs(e["coef"]) * rng.choice([-1, 1], len(e["units"]))) - base).mean(0)[j]) for _ in range(5)]
    r = dict(id=e["id"], gain_spatial=float(e["gain"].split()[0]), gain_floor=round(float(d[j]), 3), crosstalk_floor=round(float(np.abs(np.delete(d, j)).max()), 3), random_max_floor=round(float(max(rnd)), 3), n_obs=len(it))
    out.append(r); print(json.dumps(r), flush=True)
json.dump(out, open(A / "measured" / "crossdomain.json", "w"), indent=1)
