"""E63: WHEN in the denoising does the motion code act? The E42 knobs (x/y endpoint, z, grip) applied only at a subset of the 10
flow-matching steps (step 0 = t=1, pure noise; step 9 = t=0.1, almost clean). Gain of the targeted feature on unseen transport obs
(tasks 5, 7, 9) per subset: first k steps, last k steps, single steps."""
import sys
sys.path[:0] = ['library', '.']
import numpy as np, torch
sys.argv = [sys.argv[0], "0"]
exec(open("library/notes/lab/e42_action_knobs.py").read().split("TRAIN_T, TEST_T")[0])
from steerlib import knobs as KN

K = KN.load("transport", 0)
P = K["P"].to(dev)
TE = phase_obs([5, 7, 9], "transport")


def run_steps(batch, v, steps):
    st = {"i": 0}

    def hook(m, inp, out):
        i = st["i"]; st["i"] += 1
        return out + v.to(out.dtype) if i in steps else None
    h = layers(p, "expert")[0].mlp.register_forward_hook(hook)
    try:
        torch.manual_seed(0)
        with torch.no_grad():
            return p.policy._get_action_chunk(batch, None)
    finally:
        h.remove()


# how many times is expert L0's MLP called per chunk? (one per flow step expected)
cnt = {"n": 0}
h = layers(p, "expert")[0].mlp.register_forward_hook(lambda m, i, o: cnt.__setitem__("n", cnt["n"] + 1))
with torch.no_grad():
    torch.manual_seed(0); p.policy._get_action_chunk(bb(TE[:2]), None)
h.remove(); print("expert L0 MLP calls per chunk:", cnt["n"], flush=True)
N = cnt["n"]
subsets = {"all": set(range(N)), "first 1": {0}, "first 3": {0, 1, 2}, "first 5": set(range(5)), "last 5": set(range(N - 5, N)),
           "last 3": set(range(N - 3, N)), "last 1": {N - 1}}
for i in range(N):
    subsets[f"only step {i}"] = {i}
for kname, k, step in (("y", 1, 0.08), ("z", 2, 0.05), ("grip", 6, -1.0)):
    v = P[:, k] * step
    line = []
    for sname, S in subsets.items():
        d = []
        for i in range(0, len(TE), 16):
            b = bb(TE[i:i + 16])
            d.append((feats(run_steps(b, v, S)) - feats(run_steps(b, v, set())))[:, k])
        line.append(f"{sname}: {float(torch.cat(d).mean() / step):.2f}")
    print(f"knob {kname}: " + " | ".join(line), flush=True)
