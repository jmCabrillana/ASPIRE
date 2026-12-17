"""COMPILED dest_swap_kb (steering-to-weights compiler, operator experiment). The steering program's runtime logic (WHEN the lever
is on, the feedback toward the goal) is replaced by APPENDED UNITS in expert layer 0's MLP, written in closed form:
  lever   : ramp(gate_on . x)              * write P @ c(delta)                (the constant destination shift)
  feedback: ramp(gate_fb . x) * K * (goal_a - read_a . x) * write P[:, a]      (a = x, y; a proportional controller)
gate_on / gate_fb / read_a are rows fitted to the program's own decisions and the hand position on OTHER layouts (fit.py).
Code runs once at t=0 (perception: where the plate moved, as dest_swap_kb), writes the units' numbers, installs them and then
does nothing: no hooks, no per-step logic. Env: K (feedback gain, 0 = lever only), T (ramp width), READERS (readers file)."""
import os, sys
from pathlib import Path
import numpy as np, torch
LIB = Path("/home/jm/Documents/ASPIRE/aspire/steer/library"); sys.path.insert(0, str(LIB))
from steerlib import scene
from steerlib.wcircuit import Circuit
HERE = Path(__file__).parent
K = float(os.environ.get("K", "1.0")); T = float(os.environ.get("T", "4.0")); OFF = float(os.environ.get("OFF", "2.0"))
READERS = os.environ.get("READERS", str(HERE / "readers_L4.pt"))
N_ACTION_STEPS = 10
DESCRIPTION = f"dest_swap_kb compiled into appended expert-L0 units (K={K}): t=0 perception, then weights only"


def setup(ctx):
    base = ctx.task.suite.replace("_swap", "")
    r = np.load(LIB / "references" / f"{base}__{ctx.task.task_id}.npz", allow_pickle=False)
    ctx.memory["ref"] = {k: r[k] for k in ("image", "place")}


def _ramp(C, gate, up, write, const, name):          # clip(gate.x, 0, T) / T * (up.x) * write
    C.unit(gate, up, write / T, name + "+")
    C.unit(gate - T * const, -up, write / T, name + "-")


def program(t, obs, internals, ctx):
    st = ctx.memory
    if "installed" in st:
        return []
    ref = st["ref"]
    F_ref = scene.patch_features(ctx.vla, ref["image"]); F_live = scene.patch_features(ctx.vla, obs["agentview_image"])
    u_ref = scene.project(ref["place"]); m = scene.region(F_ref, u_ref, tau=0.3, radius=4)
    duv, s, _ = scene.track(F_ref, m, F_live)
    delta = (scene.backproject(u_ref + duv, ref["place"][2]) - scene.backproject(u_ref, ref["place"][2]))[:2]
    goal = ref["place"][:2] + delta
    R = torch.load(READERS); P = torch.load(LIB / "directions" / f"knobs_transport_L{R['layer']}.pt")["P"].float()
    const = R["const"].float()
    g_on = R["gate_on"] + (T / 2 - OFF) * const        # stricter gate: logit OFF-T/2 -> off, OFF+T/2 -> fully on
    g_fb = R["gate_fb"] + (T / 2 - OFF) * const
    c = torch.zeros(8); c[0], c[1] = float(delta[0]), float(delta[1])
    C = Circuit(layer=R["layer"], where="expert")
    _ramp(C, g_on, const, P @ c, const, "lever")
    if K > 0:
        for a, ax in enumerate("xy"):
            up = K * (float(goal[a]) * const - R[f"read_{ax}"])   # K * (goal_a - hand_a), linear in x
            _ramp(C, g_fb, up, P[:, a], const, "fb_" + ax)
    C.install(ctx)
    st["installed"] = True
    ctx.log("compiled", {"delta_cm": np.round(delta * 100, 1).tolist(), "units": C.n, "params": C.n_params(), "K": K})
    return []
