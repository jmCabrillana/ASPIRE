"""natural_n10.py: natural max |activation| (in RMS units, RMS from sig_all.npz) of every unit named in inrange_B4_mlp-head.json, over the
n10 EVAL split (frozen model). Answers 'is a 4 RMS push inside the neuron's own range?'. Out: measured/natural_n10.json."""
import json, numpy as np, torch; from pathlib import Path
from sig_all import Core, Units, items_for
A = Path(__file__).resolve().parents[1]; RMS = np.load(A / "measured" / "sig_all.npz")["RMS"]
C = Core(); U = Units(C); U.mx = torch.zeros(16, 2048, device="cuda"); C.run(items_for("eval"), seed=0); NAT = U.mx.cpu().numpy() / RMS
units = {u for e in json.load(open(A / "measured" / "inrange_B4_mlp-head.json")) for u in e["units"] if u.startswith("mlp")}
out = {u: round(float(NAT[int(u.split(".")[1][1:]), int(u.split(".")[2])]), 1) for u in sorted(units)}
json.dump(out, open(A / "measured" / "natural_n10.json", "w"), indent=1); print(np.percentile(list(out.values()), [0, 50, 100]))
