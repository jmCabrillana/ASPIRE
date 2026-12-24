"""build_actuator.py <inrange json> <k> [axes=x,y,z] [out=actuator.json]: turn verified in-range unit sets into an actuator for a program.
For each axis the MLP set of size k found by inrange_search.py; M[i][a] = measured change of feature i (metres, or grip units) when set a is
applied at scale 1 (mean over the eval observations, from the same JSON). Programs solve M s = wanted change, then clip pushes."""
import sys, json, numpy as np; from pathlib import Path
A = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1]); k = int(sys.argv[2]); axes = (sys.argv[3] if len(sys.argv) > 3 else "x,y,z").split(","); out = sys.argv[4] if len(sys.argv) > 4 else "actuator.json"
E = json.load(open(src)); F = ["x", "y", "z", "rx", "ry", "rz", "grip", "speed"]; CMD = dict(x=.03, y=.03, z=.03, rx=.3, ry=.3, rz=.3, grip=.5, speed=.05)
tag = E[0].get("tag", ""); RMS = np.load(A / "measured" / f"sig_all{tag}.npz")["RMS"]
sets, coef, rms, M, B = {}, {}, {}, np.zeros((len(axes), len(axes))), None
NAME = {"x": "x10", "y": "y10", "z": "z10", "grip": "grip"} if E[0].get("feats") == "early" else {a: a for a in F}
for j, a in enumerate(axes):
    e = next(e for e in E if e["kind"] == "mlp" and e["feature"] == a and e["k"] == k); B = e["B"]
    u = [(int(s.split(".")[1][1:]), int(s.split(".")[2])) for s in e["units"]]; sets[NAME[a]] = u; coef[NAME[a]] = e["coef"]
    for L, n in u: rms[f"{L}.{n}"] = float(RMS[L, n])
    for i, b in enumerate(axes): M[i, j] = e["crosstalk"][F.index(b)] * CMD[b]
json.dump(dict(axes=[NAME[a] for a in axes], sets=sets, coef=coef, rms=rms, B=B, M=M.tolist(), source=str(src.name), k=k), open(A / "measured" / out, "w"), indent=1)
print(json.dumps(dict(axes=axes, M=np.round(M, 4).tolist(), sets=sets)))
