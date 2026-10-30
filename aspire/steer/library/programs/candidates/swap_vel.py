"""Internal pick-and-place controller for LARGE moves (> 20 cm, where the endpoint lever saturates in closed loop): the VLA
generates every action; the program adds one vector at expert L0 per chunk.
  REACH (until the grasp): E42 reach knobs, endpoint shifted by the pick offset (the VLA grasps the moved object itself).
  TRANSPORT (holding, lifted, latched): E49 executed-motion knobs, deadbeat on the VLA's own next-10-step displacement (one extra
    forward pass): wanted xy move = goal - hand, capped at VMAX per chunk; z = the VLA's own until within ZR of the goal (xy),
    then down to the reference place height (+ Z_ABOVE) at <= VMAX per chunk (success fires on contact of the held object, E54).
Offsets: HYP=track (SigLIP tracking, as approach_handback) or HYP=exchange (the pick object and the destination exchanged
positions: offsets from the reference points only, no image tracking)."""
import os
from pathlib import Path

import numpy as np
import torch

from steerlib import knobs, scene

DESCRIPTION = "internal pick and place for large moves: reach knobs, then executed-motion (velocity) knobs deadbeat on the VLA's own motion"
N_ACTION_STEPS = 10
LIB = Path(__file__).resolve().parents[2]
HYP = os.environ.get("HYP", "track")
VMAX = float(os.environ.get("VMAX", "0.03"))
ZR = float(os.environ.get("ZR", "0.03"))
Z_ABOVE = float(os.environ.get("Z_ABOVE", "0.0"))
VGAIN = float(os.environ.get("VGAIN", "1.1"))
LIFT_GATE = os.environ.get("LIFT_GATE", "0") == "1"
CARRY_Z = float(os.environ.get("CARRY_Z", "0.08"))
STEP = 0.0095


def _twin(suite, task_id):
    for suffix in ("_swap", "_lan"):
        if suite.endswith(suffix):
            return suite[: -len(suffix)], task_id
    return suite, task_id


def _track(F_ref, F_live, point):
    u = scene.project(point); m = scene.region(F_ref, u, tau=0.3, radius=4)
    duv, s, s0 = scene.track(F_ref, m, F_live)
    d = scene.backproject(u + duv, point[2]) - scene.backproject(u, point[2]); d[2] = 0.0
    return d if np.linalg.norm(d[:2]) > 0.03 else np.zeros(3)


def setup(ctx):
    base = _twin(ctx.task.suite, ctx.task.task_id)
    r = np.load(LIB / "references" / f"{base[0]}__{base[1]}.npz", allow_pickle=False)
    st = ctx.memory
    st.update(ref={k: r[k] for k in ("image", "pick", "place")}, KR=knobs.load("reach", 0), KE=knobs.load("transport", 0, "early"),
              vec=None, hold=0, z0=None, grasped=False, latched=False, n=0)
    knobs.install(ctx, 0, lambda: st["vec"])


def program(t, obs, internals, ctx):
    st = ctx.memory
    ref = st["ref"]
    if "d_pick" not in st:
        if HYP == "exchange":
            st["d_pick"] = np.r_[(ref["place"] - ref["pick"])[:2], 0.0]; st["d_place"] = np.r_[(ref["pick"] - ref["place"])[:2], 0.0]
        else:
            F_ref, F_live = scene.patch_features(ctx.vla, ref["image"]), scene.patch_features(ctx.vla, obs["agentview_image"])
            st["d_pick"], st["d_place"] = _track(F_ref, F_live, ref["pick"]), _track(F_ref, F_live, ref["place"])
        ctx.log("deltas_cm", {"pick": np.round(st["d_pick"][:2] * 100, 1).tolist(), "place": np.round(st["d_place"][:2] * 100, 1).tolist()})
    eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
    st["vec"] = None
    if not st["grasped"]:
        if np.any(st["d_pick"]):
            st["vec"] = knobs.vector(st["KR"], x=st["d_pick"][0], y=st["d_pick"][1])
        return []
    on = st["hold"] >= 5 and (eef[2] > st["z0"] + 0.03 or not LIFT_GATE)   # v2: the VLA may not lift after an off-memory grasp
    on = (on or st["latched"]) and st["hold"] > 0
    st["latched"] = on
    if not on:
        return []
    goal = np.r_[ref["place"][:2] + st["d_place"][:2], ref["place"][2] + Z_ABOVE]
    want = goal - eef
    dist = float(np.linalg.norm(want[:2]))
    f0 = knobs.features(knobs.predict(ctx, obs))           # the VLA's own next motion (lever off: vec is None here)
    w = want.copy()
    if dist > VMAX:
        w[:2] *= VMAX / dist
    cmd = {"x10": (w[0] - f0["x10"]) / VGAIN, "y10": (w[1] - f0["y10"]) / VGAIN}
    if dist < ZR:
        cmd["z10"] = (float(np.clip(w[2], -VMAX, VMAX)) - f0["z10"]) / VGAIN
    elif CARRY_Z > 0:                            # v2: carry height until over the goal
        cmd["z10"] = (float(np.clip(goal[2] + CARRY_Z - eef[2], -VMAX, VMAX)) - f0["z10"]) / VGAIN
    st["vec"] = knobs.vector(st["KE"], **cmd)
    st["n"] += 1
    if st["n"] % 3 == 1:
        ctx.log("vel", {"t": t, "err_cm": np.round(want * 100, 1).tolist()})
    return []


def on_step(t, obs, action, ctx):
    st = ctx.memory
    q = float(obs["robot0_gripper_qpos"][0])
    eef = np.asarray(obs["robot0_eef_pos"])
    if 0.0005 < q < 0.03:
        st["hold"] += 1
        if st["hold"] == 1:
            st["z0"] = eef[2]
        if st["hold"] >= 5 and not st["grasped"]:
            st["grasped"] = True; ctx.log("grasped", {"t": t, "eef": np.round(eef, 3).tolist()})
    elif q >= 0.03:
        st["hold"] = 0
    return None
