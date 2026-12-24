"""actuator_from_sets.py <out.json> <id_x> <id_y> <id_z>: actuator for atlas_reach from named sets in new_entries.json, re-measuring its matrix M
(first-10-step displacement in metres per unit scale) on the frozen object_swap/5 EVAL chunks. Pushes use the RMS the sets were found with."""
import os, sys, json, numpy as np, torch; from pathlib import Path
os.environ.update(SIG_REC=str(Path(__file__).resolve().parents[3] / "outputs/programs/frozen/libero_object_swap__5"), SIG_ALLCHUNKS="1", SIG_FEATS="early")
from sig_all import Core, Units, items_for, feats_t, sc
A = Path(__file__).resolve().parents[1]; RMS = np.load(A / "measured" / "sig_all.npz")["RMS"]
E = {e["id"]: e for e in json.load(open(A / "new_entries.json"))}; ids = sys.argv[2:5]; names = ["x10", "y10", "z10"]
C = Core(); U = Units(C); it = items_for("eval"); s3 = sc.cpu().numpy()[:3]
def run(e=None):
    U.zero()
    for u, c in zip(e["units"] if e else [], e["coef"] if e else []):
        _, L, n = u.split("."); L, n = int(L[1:]), int(n); U.D[L, n] += c * 4 * float(RMS[L, n])
    f = feats_t(torch.as_tensor(C.run(it, seed=0))).numpy()[:, :3]; U.zero(); return f
base = run(); M = np.zeros((3, 3)); sets, coef, rms = {}, {}, {}
for a, (nm, i) in enumerate(zip(names, ids)):
    e = E[i]; M[:, a] = (run(e) - base).mean(0); sets[nm] = [[int(u.split(".")[1][1:]), int(u.split(".")[2])] for u in e["units"]]; coef[nm] = e["coef"]
    for L, n in sets[nm]: rms[f"{L}.{n}"] = float(RMS[L, n])
json.dump(dict(axes=names, sets=sets, coef=coef, rms=rms, B=4.0, M=M.tolist(), source=ids, k=len(sets["x10"])), open(A / "measured" / sys.argv[1], "w"), indent=1)
print(np.round(M, 4))
