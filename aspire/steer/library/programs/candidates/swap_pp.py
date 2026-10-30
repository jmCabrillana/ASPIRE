"""FULL INTERNAL swap controller (pick AND place) for layouts where the pick object moved too (goal_swap). The VLA performs
every motion, grasp and release; the program adds one vector at expert L0 per chunk:
  REACH (gripper open, nothing held yet): reach-phase endpoint knobs (E42 knobs_reach_L0) shift the VLA's internal reach target
    by the image-tracked pick offset (E41: reach and transport share the planar code). Latched off at the first grasp.
  PLACE (holding, lifted; latched): transport knobs (E42 knobs_transport_L0) with the tracked place offset + integral feedback
    once the hand is low and > 10 cm from the grasp point (= dest_swap_kb).
  RELEASE: gripper knob (E44) after settling within REL_RADIUS of the goal at place height.
Perception: SigLIP feature tracking of the reference pick and place regions (approach_handback); offsets < 3 cm = not moved.
Env: PICK (1 = reach lever on), PLACE (1), FB, REL_RADIUS, REACH_FB (feedback on the reach target from the hand's distance to the
tracked pick point once low and slow, 0 = off)."""
import os
from pathlib import Path

import numpy as np
import torch

from steerlib import scene

DESCRIPTION = "full internal swap controller: reach knobs (tracked pick offset) then transport knobs (tracked place offset, feedback) + gripper-knob release"
N_ACTION_STEPS = 10
LIB = Path(__file__).resolve().parents[2]
PICK = os.environ.get("PICK", "1") == "1"
PLACE = os.environ.get("PLACE", "1") == "1"
FB = float(os.environ.get("FB", "0.5"))
REACH_FB = float(os.environ.get("REACH_FB", "0"))
REL_RADIUS = float(os.environ.get("REL_RADIUS", "0.03"))
REL_DOSE = float(os.environ.get("REL_DOSE", "-1.5"))
HYP = os.environ.get("HYP", "track")     # track | exchange (pick and destination swapped places; offsets from the reference only)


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
    st.update(ref={k: r[k] for k in ("image", "pick", "place")},
              PR=torch.load(LIB / "directions" / "knobs_reach_L0.pt")["P"].float(),
              PT=torch.load(LIB / "directions" / "knobs_transport_L0.pt")["P"].float(),
              vec=None, hold=0, z0=None, grasp_xy=None, released=None, latched=False, grasped=False, release=False,
              settled=0, prev=None)

    def hook(m, inp, out):
        if st["vec"] is None:
            return None
        return out + st["vec"].to(out.device, out.dtype)
    ctx.hook(ctx.expert_layers[0].mlp, hook)


def program(t, obs, internals, ctx):
    st = ctx.memory
    ref = st["ref"]
    if "d_pick" not in st:
        F_ref, F_live = scene.patch_features(ctx.vla, ref["image"]), scene.patch_features(ctx.vla, obs["agentview_image"])
        st["d_pick"], st["d_place"] = _track(F_ref, F_live, ref["pick"]), _track(F_ref, F_live, ref["place"])
        if HYP == "exchange":                    # hypothesis: the pick object and the destination exchanged positions
            st["d_pick"] = np.r_[(ref["place"] - ref["pick"])[:2], 0.0]; st["d_place"] = np.r_[(ref["pick"] - ref["place"])[:2], 0.0]
        st["cmd_pick"] = st["d_pick"][:2].copy(); st["cmd_place"] = st["d_place"][:2].copy()
        ctx.log("deltas_cm", {"pick": np.round(st["d_pick"][:2] * 100, 1).tolist(),
                              "place": np.round(st["d_place"][:2] * 100, 1).tolist()})
    eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
    prev, st["prev"] = st["prev"], eef.copy()
    st["vec"] = None
    if st["released"] is not None:
        return []
    if not st["grasped"]:
        if PICK and np.any(st["d_pick"]):
            if REACH_FB > 0 and prev is not None and np.linalg.norm(eef - prev) < 0.01 and eef[2] < ref["pick"][2] + 0.06:
                err = ref["pick"][:2] + st["d_pick"][:2] - eef[:2]
                st["cmd_pick"] = st["cmd_pick"] + REACH_FB * err
                ctx.log("reach_fb", {"t": t, "err_cm": np.round(err * 100, 1).tolist()})
            c = torch.zeros(8); c[0], c[1] = float(st["cmd_pick"][0]), float(st["cmd_pick"][1])
            st["vec"] = st["PR"] @ c
        return []
    if not (PLACE and np.any(st["d_place"])):
        return []
    on = st["hold"] >= 5 and eef[2] > st["z0"] + 0.03
    on = (on or st["latched"]) and st["hold"] > 0
    st["latched"] = on
    if not on:
        return []
    goal = ref["place"][:2] + st["d_place"][:2]
    moved = np.linalg.norm(eef[:2] - st["grasp_xy"]) > 0.10
    if FB > 0 and moved and eef[2] < ref["place"][2] + 0.06:
        err = goal - eef[:2]
        st["cmd_place"] = np.clip(st["cmd_place"] + FB * err, st["d_place"][:2] - 0.2, st["d_place"][:2] + 0.2)
        ctx.log("fb", {"t": t, "err_cm": np.round(err * 100, 1).tolist()})
    ok = np.linalg.norm(goal - eef[:2]) < REL_RADIUS and eef[2] < ref["place"][2] + 0.04
    st["settled"] = st["settled"] + 1 if ok else 0
    if st["settled"] >= 2 and not st["release"]:
        st["release"] = True; ctx.log("release_lever", {"t": t, "eef": np.round(eef, 3).tolist()})
    c = torch.zeros(8); c[0], c[1] = float(st["cmd_place"][0]), float(st["cmd_place"][1])
    if st["release"]:
        c[6] = REL_DOSE
    st["vec"] = st["PT"] @ c
    return []


def on_step(t, obs, action, ctx):
    st = ctx.memory
    q = float(obs["robot0_gripper_qpos"][0])
    eef = np.asarray(obs["robot0_eef_pos"])
    if 0.0005 < q < 0.03:
        st["hold"] += 1
        if st["hold"] == 1:
            st["z0"] = eef[2]; st["grasp_xy"] = eef[:2].copy()
        if st["hold"] >= 5 and not st["grasped"]:
            st["grasped"] = True; ctx.log("grasped", {"t": t, "eef": np.round(eef, 3).tolist()})
    elif st["hold"] >= 10 and st["released"] is None:
        st["released"] = eef.round(3).tolist()
        ctx.log("release", {"t": t, "eef": st["released"]})
    if q >= 0.03 and st["released"] is None:
        st["hold"] = 0
    return None
