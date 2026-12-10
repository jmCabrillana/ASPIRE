"""WEIGHT-PROGRAM wrapper (session 7): loads appended-unit circuits (steerlib/wcircuit.py files, env CIRCUITS = comma-separated
paths under library/edits/) into the network and, optionally, runs a BASE program (env BASE = path of another program) unchanged.
The circuit itself has no runtime code: setup only swaps the target MLP's projections for grown copies holding the extra units
(restored after the episode). BASE='' = the frozen VLA + circuits only."""
import importlib.util
import os
from pathlib import Path

LIB = Path(__file__).resolve().parents[2]
CIRCUITS = [c for c in os.environ.get("CIRCUITS", "").split(",") if c]
BASE = os.environ.get("BASE", "")
N_ACTION_STEPS = 10
DESCRIPTION = f"circuits {CIRCUITS} + base {BASE or 'frozen'}"
_m = None
if BASE:
    _spec = importlib.util.spec_from_file_location("wc_base", (LIB / BASE) if not os.path.isabs(BASE) else BASE)
    _m = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_m)
    N_ACTION_STEPS = getattr(_m, "N_ACTION_STEPS", 10)


def setup(ctx):
    import sys
    sys.path.insert(0, str(LIB))
    from steerlib.wcircuit import Circuit
    for c in CIRCUITS:
        C = Circuit.load(LIB / "edits" / c)
        C.install(ctx)
        ctx.log("circuit", {"file": c, "layer": C.layer, "units": C.n, "params": C.n_params()})
    if _m is not None and hasattr(_m, "setup"):
        _m.setup(ctx)


def program(t, obs, internals, ctx):
    return _m.program(t, obs, internals, ctx) if _m is not None and hasattr(_m, "program") else []


def on_step(t, obs, action, ctx):
    return _m.on_step(t, obs, action, ctx) if _m is not None and hasattr(_m, "on_step") else None


def on_end(result, ctx):
    return _m.on_end(result, ctx) if _m is not None and hasattr(_m, "on_end") else None
