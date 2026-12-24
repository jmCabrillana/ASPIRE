"""build_atlas.py: writes ATLAS.md from recorded.json (entries taken from earlier cards) and measured/*.json (entries re-measured here)."""
import json, glob, numpy as np; from pathlib import Path
H = Path(__file__).resolve().parent; rec = json.load(open(H / "recorded.json")); K = []
for f in sorted(glob.glob(str(H / "measured/knobs_L*.json"))): K += json.load(open(f))
NM = {Path(f).stem: json.load(open(f)) for f in glob.glob(str(H / "measured/neuron_map_*.json"))}
L = ["# SmolVLA atlas (seed, 2026-12-22)", "",
     "A map from places in the frozen SmolVLA (`lerobot/smolvla_libero`) to what they read or do to the action. Each entry names the place, what writing",
     "or reading it does, its measured size, and its source. Measured entries come from `measure_knobs.py` and `neuron_map.py` on 40 saved LIBERO",
     "observations (frozen model, fixed flow noise). Recorded entries are copied from earlier cards and are NOT re-measured here.", "",
     "Places, in data order: inputs (image patches, state token) -> SmolVLM layers 0-15 (prefix keys/values) -> action expert layers 0-15",
     "(self-attention among the 50 action tokens, cross-attention to the prefix on odd layers, MLP with 2048 neurons) -> velocity -> 10 flow steps.", "",
     "## 1. Action knobs: one direction per hand feature (measured, 72 entries)", "",
     "Command = 3 cm for x, y, z; 0.3 for rotations; 0.5 for the gripper; 0.05 for speed. Gain = achieved / commanded (1 = exact).",
     "Cross-talk = largest change of another feature, in its own command units. Random = gain of a random direction with the same norm.",
     "Neurons for 90% = how many of the 2048 MLP neurons carry 90% of the knob when written as the least-norm neuron activation pattern.", "",
     "| layer | phase | x | y | z | rx | ry | rz | grip | speed | worst cross-talk | random (max) | neurons for 90% |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for l in (0, 4, 8):
    for ph in ("reach", "transport", "prerelease"):
        E = {e["feature"]: e for e in K if e["id"].startswith(f"knob.{ph}.L{l}.")}
        if not E: continue
        g = " | ".join(f"{E[f]['gain']:.2f}" for f in ["x", "y", "z", "rx", "ry", "rz", "grip", "speed"])
        worst = max(E.values(), key=lambda e: e["crosstalk_max"])
        L.append(f"| {l} | {ph} | {g} | {worst['crosstalk_max']:.2f} ({worst['feature']}) | {max(e['random_gain'] for e in E.values()):.2f} | {min(e['neurons_for_90pct'] for e in E.values())}-{max(e['neurons_for_90pct'] for e in E.values())} |")
kept = np.array([[e["kept_top16"], e["kept_top64"], e["kept_top256"]] for e in K], float)
L += ["", f"Writing only the top 16 / 64 / 256 neurons of the least-norm pattern keeps {kept[:,0].mean():.0%} / {kept[:,1].mean():.0%} / {kept[:,2].mean():.0%} of the effect (mean over 72).",
      "So in that pattern the knobs are DENSE. The x and z knobs move other features by up to 0.9 command units here, more than the < 0.1 recorded in R03",
      "(different observation set: libero_spatial starts); y, rotations and speed stay clean. Prerelease knobs are weaker (rx, ry, speed 0.5-0.7).", "",
      "## 2. Sparse neuron sets (measured, expert layer 0, reach phase)", "",
      "Each neuron's signature = how one unit of its activation moves the 8 features. Orthogonal matching pursuit picks the fewest neurons that move one",
      "feature and hold the others; verified by a forward pass. 'Push' = the largest activation needed, in multiples of that neuron's normal size (RMS).", "",
      "| feature | 4 neurons | gain | cross-talk | push (x RMS) | 32 neurons: gain | cross-talk | push (x RMS) |", "|---|---|---|---|---|---|---|---|"]
for name, m in NM.items():
    for f, rows in m["features"].items():
        a, b = rows.get("4") or rows.get(4), rows.get("32") or rows.get(32)
        L.append(f"| {f} | {', '.join(map(str, a['neurons']))} | {a['gain']:.2f} | {a['crosstalk_max']:.2f} | {a['act_in_rms']:.0f} | {b['gain']:.2f} | {b['crosstalk_max']:.2f} | {b['act_in_rms']:.0f} |")
L += ["", "Reading: a handful of named neurons CAN move each translation, rz and speed, but only when driven 30-570 times beyond their normal size.",
      "rx and the gripper do not separate cleanly. Open problem for discovery: sparse AND in-range neuron sets (constrain the push, search jointly, other layers).", "",
      "## 3. Other places (recorded from earlier cards, not re-measured)", "", "| entry | kind | place | what it does | evidence | source |", "|---|---|---|---|---|---|"]
for e in rec: L.append(f"| {e['id']} | {e['kind']} | {e['site']} | {e['does']} | {e['gain']} | {e['source']} |")
L += ["", "Files: `measured/` (per-entry JSON, neuron signatures and RMS as .npy), `recorded.json`. Rebuild: `python build_atlas.py`."]
(H / "ATLAS.md").write_text("\n".join(L) + "\n"); print("ATLAS.md", len(L), "lines")
