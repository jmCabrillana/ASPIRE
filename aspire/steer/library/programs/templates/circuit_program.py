"""Generated WEIGHT PROGRAM (session 7): appended-unit circuits loaded into the expert for the episode; no runtime logic.
Circuit files: CIRCUIT_PATHS"""
from pathlib import Path

PATHS = CIRCUIT_LIST
N_ACTION_STEPS = 10
DESCRIPTION = "appended-unit circuits (steerlib/wcircuit.py): " + ", ".join(Path(p).name for p in PATHS)


def setup(ctx):
    from steerlib.wcircuit import Circuit
    for p in PATHS:
        C = Circuit.load(p)
        C.install(ctx)
        ctx.log("circuit", {"file": Path(p).name, "layer": C.layer, "units": C.n, "params": C.n_params()})
