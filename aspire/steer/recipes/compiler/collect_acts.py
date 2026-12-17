"""Steering-to-weights compiler, step 1 (operator): expert-layer MLP inputs of the frozen VLA on the observations of saved
dest_swap_kb episodes (every chunk start), with the program's own decisions from its logs as labels:
on = lever active (t >= lever_on, before release), fb = feedback step, eef xy = hand position, goal = ref place + tracked delta.
Per observation, 12 random (flow step, action token) MLP-input vectors are kept: a circuit acts on every token and step."""
import glob, json, sys, re
from pathlib import Path
import numpy as np, torch
ROOT = Path("/home/jm/Documents/ASPIRE/aspire/steer"); sys.path.insert(0, str(ROOT))
from steer.lab import Lab
from steer.rollout import Policy
LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 0
REF = ROOT / "library" / "references"
files = sorted(glob.glob(str(ROOT / "outputs/programs/dest_swap_kb*/libero_spatial_swap__*/episode_*.npz")))
policy = Policy(); lab = Lab(policy)
mlp = policy.policy.model.vlm_with_expert.lm_expert.layers[LAYER].mlp
buf = []
mlp.register_forward_pre_hook(lambda m, inp: buf.append(inp[0].detach()[0].float().cpu()))
rng = np.random.default_rng(0); X, rows, S = [], [], []
for f in files:
    js = Path(f).with_suffix(".json")
    if not js.exists():
        continue
    log = json.load(open(js))["trace"]["log"]
    task = int(re.search(r"swap__(\d+)", f).group(1)); prog = Path(f).parts[-3]
    ev = {k: [l for l in log if l["key"] == k] for k in ("place", "lever_on", "fb", "release")}
    if not ev["place"]:
        continue
    t_on = ev["lever_on"][0]["t"] if ev["lever_on"] else 10**9
    t_rel = ev["release"][0]["t"] if ev["release"] else 10**9
    fb_t = {l["t"] for l in ev["fb"]}
    ref = np.load(REF / f"libero_spatial__{task}.npz")
    goal = ref["place"][:2] + np.array(ev["place"][0]["value"]["delta_cm"]) / 100
    e = Lab.load(f)
    for i, t in enumerate(e.data["t"]):
        buf.clear()
        with torch.no_grad():
            lab.chunk(e.obs(i), e.instruction, seed=0)
        A = torch.stack(buf)                                   # (flow steps, tokens, d)
        idx = rng.choice(A.shape[0] * A.shape[1], 12, replace=False)
        X.append(A.reshape(-1, A.shape[-1])[idx].half()); S.append(torch.tensor(idx // A.shape[1]))
        rows.append(dict(file=f, prog=prog, task=task, t=int(t), on=int(t_on <= t < t_rel), fb=int(t in fb_t),
                         eef=e.data["robot0_eef_pos"][i].tolist(), q=float(e.data["robot0_gripper_qpos"][i][0]),
                         goal=goal.tolist(), success=bool(e.success)))
    print(f, len(rows), flush=True)
torch.save({"X": torch.stack(X), "step": torch.stack(S), "rows": rows, "layer": LAYER, "A_shape": list(A.shape)}, Path(__file__).with_name(f"acts_L{LAYER}.pt"))
print("done", len(rows))
