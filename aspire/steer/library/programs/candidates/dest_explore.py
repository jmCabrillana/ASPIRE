"""EXPLORATION through the internal destination knob (no perception): the VLA picks, carries and places by itself; while it holds
the object (gated on holding + lift, latched) the E42 transport knobs shift its internal destination by a FIXED offset
OFF="dx,dy" (m); when the hand stalls after the transport, the z knob lowers the endpoint (descend assist, E54: success fires on
contact of the held object). Used on development episodes with a grid of offsets: the successful offsets locate the moved
destination without any image tracking, and the successful episodes are training data for self-distillation (E50 recipe).
Env: OFF (default from the per-episode grid GRID if set: 'r,n' = n x n grid over +-r m, offset index = run counter % n^2, GRID_START), DESC_DZ."""
import os

import numpy as np

from steerlib import knobs

DESCRIPTION = "internal destination exploration: fixed knob offset while holding + descend assist (no perception)"
N_ACTION_STEPS = 10
DESC_DZ = float(os.environ.get("DESC_DZ", "0.08"))


def _offset(ep):
    if "OFF" in os.environ:
        return np.array([float(x) for x in os.environ["OFF"].split(",")])
    r, n = os.environ.get("GRID", "0.24,5").split(",")
    r, n = float(r), int(n)
    g = np.linspace(-r, r, n)
    k = ep % (n * n)
    return np.array([g[k // n], g[k % n]])


_COUNT = [int(os.environ.get("GRID_START", "0"))]


def setup(ctx):
    st = ctx.memory
    st["off"] = _offset(_COUNT[0]); _COUNT[0] += 1
    st.update(K=knobs.load("transport", 0), vec=None, hold=0, z0=None, grasp_xy=None, latched=False, prev=None, nstall=0,
              descend=False)
    knobs.install(ctx, 0, lambda: st["vec"])


def program(t, obs, internals, ctx):
    st = ctx.memory
    if not st.get("logged"):
        st["logged"] = True
        ctx.log("offset_cm", np.round(st["off"] * 100, 1).tolist())
    eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
    on = st["hold"] >= 5 and st["z0"] is not None and eef[2] > st["z0"] + 0.03
    on = (on or st["latched"]) and st["hold"] > 0
    st["latched"] = on
    prev, st["prev"] = st["prev"], eef.copy()
    if not on:
        st["vec"] = None
        return []
    moved = np.linalg.norm(eef[:2] - st["grasp_xy"]) > 0.10
    st["nstall"] = st["nstall"] + 1 if (prev is not None and moved and np.linalg.norm(eef - prev) < 0.015) else 0
    if st["nstall"] >= 2 and not st["descend"]:
        st["descend"] = True
        ctx.log("descend", {"t": t, "eef": np.round(eef, 3).tolist()})
    st["vec"] = knobs.vector(st["K"], x=st["off"][0], y=st["off"][1], z=-DESC_DZ if st["descend"] else 0.0)
    return []


def on_step(t, obs, action, ctx):
    st = ctx.memory
    q = float(obs["robot0_gripper_qpos"][0])
    eef = np.asarray(obs["robot0_eef_pos"])
    if 0.0005 < q < 0.03:
        st["hold"] += 1
        if st["hold"] == 1:
            st["z0"] = eef[2]; st["grasp_xy"] = eef[:2].copy()
    elif q >= 0.03:
        st["hold"] = 0
    return None
