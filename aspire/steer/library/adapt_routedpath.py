"""ABLATION ENTRY (session 7, Astra's isolation test): re-use the task-path circuits compiled by s7_taskpath and the route keys of
s7_routed for the same instruction (artefact cache keyed by instruction text), with the path's gate replaced by the hard
per-episode route. 0 episodes, no new training."""
from pathlib import Path

import torch

LIB = Path(__file__).resolve().parent
HERE = LIB.parent


def adapt(env):
    tp = rk = None
    for d in sorted((HERE / "outputs/adapt/s7_taskpath").glob("*/")):
        f = sorted(d.glob("taskpath_L*.pt"))
        if f and torch.load(f[0]).get("instr") == env.instruction:
            tp = [str(x) for x in f]
    for d in sorted((HERE / "outputs/adapt/s7_routed").glob("*/")):
        k = d / "route_key.pt"
        if k.exists() and torch.load(k).get("instr") == env.instruction:
            rk = str(k)
    if not tp or not rk:
        env.log(f"no cached artefacts ({tp}, {rk})"); return "none"
    prog = env.workdir / "routed_path_program.py"
    prog.write_text((LIB / "programs/templates/routed_path_program.py").read_text()
                    .replace("CIRCUIT_LIST", repr(tp)).replace("KEY_PATH", rk))
    return str(prog)
