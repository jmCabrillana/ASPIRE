"""DIAGNOSTIC: run a generated circuit program (env CIRCUIT_PROGRAM) and log, per chunk, each circuit's mean gate s = [silu(a) -
silu(a - T)] / T over action tokens at the last flow step (from the first unit pair of each layer). Same behaviour as the program."""
import ast
import os
from pathlib import Path

import torch
import torch.nn.functional as F

SRC = Path(os.environ["CIRCUIT_PROGRAM"]).read_text()
PATHS = ast.literal_eval(SRC.split("PATHS = ")[1].split("\n")[0])
N_ACTION_STEPS = 10
DESCRIPTION = "gate logger for " + os.environ["CIRCUIT_PROGRAM"]


def setup(ctx):
    from steerlib.wcircuit import Circuit
    st = ctx.memory; st["g"] = {}
    for p in PATHS:
        C = Circuit.load(p); C.install(ctx)
        mlp = (ctx.expert_layers if C.where == "expert" else ctx.vlm_layers)[C.layer].mlp
        T = float(C.W[0].norm() and 1.0)

        def h(m, i, o, L=C.layer, n=C.n):
            a1, a2 = o[0, :, -n].float(), o[0, :, -n + 1].float()
            T_ = float((a1 - a2).mean())                          # gate offset = T * (const . x) ~ T
            st["g"].setdefault(L, []).append(float(((F.silu(a1) - F.silu(a2)) / max(T_, 1e-3)).mean()))
        ctx.hook(mlp.gate_proj, h)


def program(t, obs, internals, ctx):
    st = ctx.memory
    if st["g"]:
        ctx.log("gate", {L: round(v[-1], 3) for L, v in st["g"].items()})     # last call = last flow step of the previous chunk
    return []
