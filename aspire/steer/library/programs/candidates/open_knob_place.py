"""Skill composition for 'open the X and put the Y in it' (goal_lan 3 type): sequence two sub-skills of the frozen VLA and
supply the one thing neither sub-skill knows, the location of the container that the first sub-skill opened, from the
robot's OWN motion during that sub-skill (proprioception only, no simulator state).

phase 1 'open' : the VLA runs sub-instruction 1 (canonical first clause, e.g. 'open the top drawer of the cabinet').
                 The program records the eef path: the turnaround point (where the reach toward the handle reverses into
                 the pull) is the closed drawer's handle; the pull vector says where the drawer came out.
phase 2 'pick' : once the pull has stopped, sub-instruction 2 (a trained instruction with the same object, so the VLA
                 grasps it); session 1 (lan3 decomposition probe) showed the VLA picks but never places into the drawer.
phase 3 'carry': once holding and lifted, the program carries the object above the opened container (handle turnaround
                 + FRAC * pull vector, + DZ) and releases it.
Parameters (env, for the dev-episode grid): SUB1, SUB2, FRAC, DZ, ZC.
"""
import os

from pathlib import Path

import numpy as np
import torch
from steerlib import knobs
from scipy.spatial.transform import Rotation as R

DESCRIPTION = "sequence open-skill and the VLA's own trained carry; the carry's memorised place point is moved INTO the self-located opened drawer by the E42 knobs (x, y, z) with feedback; gripper-knob release"
N_ACTION_STEPS = 10
STEP = 0.0095
REF = Path(__file__).resolve().parents[2] / "references"
SUB1 = os.environ.get("SUB1", "open the top drawer of the cabinet")
SUB2 = os.environ.get("SUB2", "put the bowl on top of the cabinet")
SUB2_REF = os.environ.get("SUB2_REF", "libero_goal__4")   # reference of SUB2's memorised place point
FRAC = float(os.environ.get("FRAC", "0.5"))     # fraction of the pull vector from the closed-handle point
DZ = float(os.environ.get("DZ", "0.06"))        # release height above the handle
ZC = float(os.environ.get("ZC", "0.11"))        # carry height above the handle
ZCLEAR = float(os.environ.get("ZCLEAR", "0.07"))  # gripper height above the handle at which the object clears the drawer front
OUT = float(os.environ.get("OUT", "0.0"))       # extra offset along the pull direction (m)
VLA_CARRY = int(os.environ.get("VLA_CARRY", "0"))  # 1: the VLA carries with SUB2, the program takes over above the container
NEAR = float(os.environ.get("NEAR", "0.04"))    # horizontal distance to the container at which the program takes over
GAIN = float(os.environ.get("GAIN", "3"))       # program carry gain (2 shook the bowl loose)
LIFT = float(os.environ.get("LIFT", "0.03"))    # the VLA lifts the object this much before the program takes over
VMAX = float(os.environ.get("VMAX", "1.0"))     # program speed cap (action units)
VFRAME = int(os.environ.get("VFRAME", "0"))     # 1: virtual frame for the VLA's own carry skill (SUB2 = its instruction)
VZ = float(os.environ.get("VZ", "0.10"))        # believed place height maps to handle + VZ
ROTGAIN = float(os.environ.get("ROTGAIN", "0.4"))
HOME = int(os.environ.get("HOME_RESET", "1"))    # return to the episode's start pose before the next sub-skill


FB = float(os.environ.get("FB", "0.5"))
REL_R = float(os.environ.get("REL_R", "0.025"))
ZKNOB = os.environ.get("ZKNOB", "1") == "1"


def setup(ctx):
    ctx.instruction = SUB1
    ctx.memory.update(mode="open", path=[], t_switch=None, vec=None, K=knobs.load("transport", 0), cmd=None, settled=0,
                      fire=False, prev=None, ref_place=np.load(REF / f"{SUB2_REF}.npz")["place"])
    knobs.install(ctx, 0, lambda: ctx.memory["vec"])
    ctx.log("subs", [SUB1, SUB2])


def program(t, obs, internals, ctx):
    """Knob lever on the VLA's own carry (SUB2) while holding and lifted: destination = the self-located drawer interior."""
    mem = ctx.memory
    mem["vec"] = None
    if mem["mode"] != "pick" or mem.get("hold", 0) < 8 or mem.get("released"):
        return []
    eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
    if not mem.get("lever") and eef[2] < mem["z_grasp"] + 0.04:
        return []
    goal = np.array([mem["target"][0], mem["target"][1], mem["handle"][2] + DZ])
    if mem["cmd"] is None:
        mem["cmd"] = goal - mem["ref_place"]
        if not ZKNOB:
            mem["cmd"][2] = 0.0
        mem["lever"] = True
        ctx.log("lever_on", {"t": t, "cmd_cm": np.round(mem["cmd"] * 100, 1).tolist(), "goal": np.round(goal, 3).tolist()})
    prev, mem["prev"] = mem["prev"], eef.copy()
    err = goal - eef
    if FB > 0 and prev is not None and np.linalg.norm(eef - prev) < 0.015 and np.linalg.norm(err[:2]) < 0.15:
        mem["cmd"][:2] += FB * err[:2]
        if ZKNOB and np.linalg.norm(err[:2]) < 0.04:
            mem["cmd"][2] += FB * err[2]
        ctx.log("fb", {"t": t, "err_cm": np.round(err * 100, 1).tolist()})
    ok = np.linalg.norm(err[:2]) < REL_R and abs(err[2]) < 0.03
    mem["settled"] = mem["settled"] + 1 if ok else 0
    if mem["settled"] >= 2 and not mem["fire"]:
        mem["fire"] = True
        ctx.log("release_knob", {"t": t, "eef": np.round(eef, 3).tolist()})
    mem["vec"] = knobs.vector(mem["K"], x=mem["cmd"][0], y=mem["cmd"][1], z=mem["cmd"][2], grip=-1.5 if mem["fire"] else 0.0)
    return []


def _pull(path):
    """Turnaround point and pull vector from the eef path of the opening sub-skill (horizontal plane)."""
    P = np.array(path)
    start = P[0]
    d = np.linalg.norm((P - start)[:, :2], axis=1)
    i = int(np.argmax(d))                       # farthest point from the start = the handle (reach ends there)
    return i, P[i], P[-1] - P[i]


def on_step(t, obs, action, ctx):
    mem = ctx.memory
    eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
    q = float(obs["robot0_gripper_qpos"][0])
    if mem["mode"] == "open":
        mem["path"].append(eef.copy())
        mem.setdefault("quat0", np.asarray(obs["robot0_eef_quat"], dtype=float).copy())
        P = np.array(mem["path"])
        i, handle, pull = _pull(mem["path"])
        moved = np.linalg.norm(pull[:2])
        # the pull is over when the hand has come back >= 6 cm from the handle and has stopped moving along the pull
        recent = np.linalg.norm((P[-1] - P[max(0, len(P) - 8)])[:2]) if len(P) > 8 else 1.0
        if (moved > 0.06 and recent < 0.008 and len(P) - i > 10) or t >= 150:
            mem.update(mode="pick", handle=handle, pull=pull, t_switch=t)
            u = pull[:2] / (np.linalg.norm(pull[:2]) + 1e-9)
            tgt = handle.copy()
            tgt[:2] += FRAC * pull[:2] + OUT * u
            mem["target"] = tgt
            mem["mode"] = "home" if HOME else "pick"
            if not HOME:
                ctx.instruction = SUB2
                ctx.policy.reset()
            ctx.log("switch", {"t": t, "handle": np.round(handle, 3).tolist(), "pull_cm": np.round(pull * 100, 1).tolist(),
                               "target": np.round(tgt, 3).tolist()})
        return None
    if mem["mode"] == "home":                 # each sub-skill was trained from the start pose: go back there first
        home = mem["path"][0]
        mem["n_home"] = mem.get("n_home", 0) + 1
        rot = (R.from_quat(mem["quat0"]) * R.from_quat(np.asarray(obs["robot0_eef_quat"], dtype=float)).inv()).as_rotvec()
        if (np.linalg.norm(home - eef) < 0.02 and np.linalg.norm(rot) < 0.1) or mem["n_home"] > 60:
            mem["mode"] = "pick"
            ctx.instruction = SUB2
            ctx.policy.reset()
            ctx.log("home", {"t": t, "eef": np.round(eef, 3).tolist(), "rot_deg": round(float(np.degrees(np.linalg.norm(rot))), 1)})
            return None
        a = np.zeros(7, dtype=np.float32)
        a[:3] = np.clip((home - eef) / (STEP * 3), -1, 1)
        a[3:6] = np.clip(rot / 0.5 * ROTGAIN, -1, 1)              # OSC: world-frame axis-angle delta, 1 <-> 0.5 rad
        a[6] = -1.0
        return a
    if mem["mode"] == "pick":
        holding = 0.0005 < q < 0.03
        mem["hold"] = mem.get("hold", 0) + 1 if holding else (0 if not mem.get("lever") else mem.get("hold", 0))
        if holding and mem["hold"] == 1:
            mem["z_grasp"] = eef[2]
        if mem.get("lever") and q >= 0.03 and not mem.get("released"):
            mem["released"] = True
            ctx.log("release", {"t": t, "eef": np.round(eef, 3).tolist(), "target": np.round(mem["target"], 3).tolist()})
    return None
