"""Step 3: offline fidelity on the held-out layout (2): the compiled units' output, read through the knob Jacobian (Jm: vector ->
endpoint shift in cm), against the shift the program itself commanded at each chunk (logs: delta while on, cmd during feedback)."""
import json, sys
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
HERE = Path(__file__).parent; LIB = Path("/home/jm/Documents/ASPIRE/aspire/steer/library")
K = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0; T = 4.0; L = int(sys.argv[2]) if len(sys.argv) > 2 else 0
d = torch.load(HERE / f"acts_L{L}.pt"); X = d["X"].float(); rows = d["rows"]
R = torch.load(HERE / f"readers_L{L}.pt"); Kn = torch.load(LIB / "directions" / f"knobs_transport_L{L}.pt"); P, Jm = Kn["P"].float(), Kn["Jm"].float()
const = R["const"].float(); step = 0.0095 * 50      # Jm units: endpoint feature per vector unit (feature = clipped sum * STEP)
def ramp(a): return (F.silu(a) - F.silu(a - T)) / T
res = []
logs = {}
for i, r in enumerate(rows):
    if r["task"] != 2:
        continue
    if r["file"] not in logs:
        logs[r["file"]] = json.load(open(Path(r["file"]).with_suffix(".json")))["trace"]["log"]
    lg = logs[r["file"]]; delta = np.array([l for l in lg if l["key"] == "place"][0]["value"]["delta_cm"]) / 100
    fbs = {l["t"]: np.array(l["value"]["cmd_cm"]) / 100 for l in lg if l["key"] == "fb"}
    prog = fbs.get(r["t"], delta) if r["on"] else np.zeros(2)
    x = X[i]                                            # (12 tokens, d)
    c = torch.zeros(8); c[:2] = torch.tensor(delta, dtype=torch.float32)
    out = ramp(x @ (R["gate_on"] + T / 2 * const))[:, None] * (P @ c)[None]
    goal = torch.tensor(r["goal"], dtype=torch.float32)
    for a, ax in enumerate("xy"):
        e = K * (goal[a] * (x @ const) - x @ R[f"read_{ax}"])
        out = out + (ramp(x @ (R["gate_fb"] + T / 2 * const)) * e)[:, None] * P[:, a][None]
    feat = (out @ Jm.T)[:, :2].mean(0).numpy()          # commanded endpoint shift (knob units = metres)
    res.append((r["on"], r["fb"], prog, feat, r["t"], r["file"]))
on = np.array([x[0] for x in res]); fb = np.array([x[1] for x in res])
pg = np.array([x[2] for x in res]); cf = np.array([x[3] for x in res])
err = np.linalg.norm(pg - cf, axis=1) * 100
print(f"K={K}: layout 2, {len(res)} chunks; |compiled - program| shift error (cm): off median {np.median(err[on == 0]):.1f}, "
      f"lever median {np.median(err[(on == 1) & (fb == 0)]):.1f}, feedback median {np.median(err[fb == 1]):.1f}")
print("leak when off (cm, 90th pct):", np.percentile(np.linalg.norm(cf[on == 0], axis=1) * 100, 90).round(1),
      "| program shift when on (median cm):", np.median(np.linalg.norm(pg[on == 1], axis=1) * 100).round(1))
