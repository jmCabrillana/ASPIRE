"""Internal swap controller with a PHASE-SWITCHED lever (E49). The VLA picks by itself; the program, at expert L0 only:
  TRANSPORT (holding, lifted; latched): the E42 endpoint knobs move the VLA's internal destination by the image-tracked offset
    (= dest_swap_kb without feedback): the VLA carries the bowl toward the moved plate.
  FINAL APPROACH (hand within VEL_R of the goal, or stalled): the E49 knobs on the EXECUTED motion (displacement of the first 10
    steps): every chunk, one extra forward pass predicts the VLA's own 10-step displacement f0, and the knob command is
    (wanted - f0) with wanted = goal - hand, capped at VMAX per chunk (deadbeat on the motion that is actually executed; the
    receding horizon postpones the VLA's own last few cm forever, E47). z is set the same way once within ZR (xy): goal height =
    reference place height + Z_ABOVE. Rotation knobs are held at the VLA's own value (0 change).
  RELEASE: the gripper knob (E44: closed form, selective) once the hand is within REL_RADIUS (xy) and below place + REL_DZ.
The VLA still produces every action; the program only adds one vector at expert L0 per chunk.
Env: VEL_R, VMAX, ZR, Z_ABOVE, REL_RADIUS, REL_DZ, REL_DOSE, VGAIN (assumed gain of the early knobs), FINAL (vel | none)."""
import os
from pathlib import Path

import numpy as np
import torch

from steerlib import scene

DESCRIPTION = "E49 phase-switched internal swap controller: endpoint knobs (tracked offset) for the transport, executed-motion knobs (deadbeat, extra forward pass) for the final approach, gripper-knob release"
N_ACTION_STEPS = 10
LIB = Path(__file__).resolve().parents[2]
VEL_R = float(os.environ.get("VEL_R", "0.10"))
VMAX = float(os.environ.get("VMAX", "0.03"))
ZR = float(os.environ.get("ZR", "0.03"))
Z_ABOVE = float(os.environ.get("Z_ABOVE", "0.02"))
REL_RADIUS = float(os.environ.get("REL_RADIUS", "0.015"))
REL_DZ = float(os.environ.get("REL_DZ", "0.04"))
REL_DOSE = float(os.environ.get("REL_DOSE", "-1.5"))
VGAIN = float(os.environ.get("VGAIN", "1.1"))
FINAL = os.environ.get("FINAL", "vel")
STEP = 0.0095


def _twin(suite, task_id):
    for suffix in ("_swap", "_lan"):
        if suite.endswith(suffix):
            return suite[: -len(suffix)], task_id
    return suite, task_id


def setup(ctx):
    base = _twin(ctx.task.suite, ctx.task.task_id)
    r = np.load(LIB / "references" / f"{base[0]}__{base[1]}.npz", allow_pickle=False)
    st = ctx.memory
    st.update(ref={k: r[k] for k in ("image", "pick", "place")},
              P8=torch.load(LIB / "directions" / "knobs_transport_L0.pt")["P"].float(),
              PE=torch.load(LIB / "directions" / "early_transport_L0.pt")["P"].float(),
              vec=None, hold=0, z0=None, released=None, latched=False, final=False, release=False, prev=None)

    def hook(m, inp, out):
        if st["vec"] is None:
            return None
        return out + st["vec"].to(out.device, out.dtype)
    ctx.hook(ctx.expert_layers[0].mlp, hook)


@torch.no_grad()
def _natural(ctx, obs, vec):
    """The VLA's predicted chunk (unnormalised, 50 x 7) with `vec` at expert L0 (one extra forward pass)."""
    st = ctx.memory
    st["vec"] = vec
    try:
        p = ctx.policy
        a = p.policy.predict_action_chunk(p.pre(p.batch(obs, ctx.instruction)))
        return np.stack([p.post(a[:, i]).squeeze(0).float().cpu().numpy() for i in range(a.shape[1])])
    finally:
        st["vec"] = None


def program(t, obs, internals, ctx):
    st = ctx.memory
    ref = st["ref"]
    if "delta" not in st:
        F_ref = scene.patch_features(ctx.vla, ref["image"])
        F_live = scene.patch_features(ctx.vla, obs["agentview_image"])
        u_ref = scene.project(ref["place"])
        m = scene.region(F_ref, u_ref, tau=0.3, radius=4)
        duv, s, s0 = scene.track(F_ref, m, F_live)
        d = scene.backproject(u_ref + duv, ref["place"][2]) - scene.backproject(u_ref, ref["place"][2])
        st["delta"] = np.r_[d[:2], 0.0]
        ctx.log("place", {"delta_cm": np.round(d[:2] * 100, 1).tolist(), "score": round(s, 3)})
    eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
    on = st["hold"] >= 5 and st["z0"] is not None and eef[2] > st["z0"] + 0.03
    on = (on or st["latched"]) and st["released"] is None and st["hold"] > 0
    st["latched"] = on
    st["vec"] = None
    prev, st["prev"] = st["prev"], eef.copy()
    if not on:
        return []
    goal = np.r_[ref["place"][:2] + st["delta"][:2], ref["place"][2] + Z_ABOVE]
    want = goal - eef
    dist = float(np.linalg.norm(want[:2]))
    stalled = prev is not None and np.linalg.norm(eef - prev) < 0.01
    c8 = torch.zeros(8); c8[0], c8[1] = float(st["delta"][0]), float(st["delta"][1])
    base_vec = st["P8"] @ c8                                       # transport lever (endpoint knobs)
    if FINAL == "vel" and (dist < VEL_R or (stalled and dist < 2 * VEL_R)) and not st["final"]:
        st["final"] = True
        ctx.log("final_on", {"t": t, "dist_cm": round(dist * 100, 1), "stalled": bool(stalled)})
    if not st["final"]:
        st["vec"] = base_vec
        return []
    nat = _natural(ctx, obs, None)                                 # VLA's own executed-part motion, lever off
    f0 = np.clip(nat[:10, :3], -1, 1).sum(0) * STEP
    w = want.copy()
    n = np.linalg.norm(w[:2])
    if n > VMAX:
        w[:2] *= VMAX / n
    c = torch.zeros(7)
    c[0], c[1] = float((w[0] - f0[0]) / VGAIN), float((w[1] - f0[1]) / VGAIN)
    if dist < ZR:
        c[2] = float((np.clip(w[2], -VMAX, VMAX) - f0[2]) / VGAIN)
    if dist < REL_RADIUS and eef[2] < ref["place"][2] + REL_DZ and not st["release"]:
        st["release"] = True
        ctx.log("release_lever", {"t": t, "eef": np.round(eef, 3).tolist()})
    if st["release"]:
        c[6] = REL_DOSE
    st["vec"] = st["PE"] @ c
    ctx.log("vel", {"t": t, "err_cm": np.round(want * 100, 1).tolist(), "f0_cm": np.round(f0 * 100, 1).tolist(),
                    "c_cm": np.round(c[:3].numpy() * 100, 1).tolist()})
    return []


def on_step(t, obs, action, ctx):
    st = ctx.memory
    q = float(obs["robot0_gripper_qpos"][0])
    eef = np.asarray(obs["robot0_eef_pos"])
    if 0.0005 < q < 0.03:
        st["hold"] += 1
        if st["hold"] == 1:
            st["z0"] = eef[2]; st["grasp_xy"] = eef[:2].copy()
    elif st["hold"] >= 10 and st["released"] is None:
        st["released"] = eef.round(3).tolist()
        ctx.log("release", {"t": t, "eef": st["released"],
                            "goal": np.round(st["ref"]["place"][:2] + st["delta"][:2], 3).tolist()})
    if q >= 0.03 and st["released"] is None:
        st["hold"] = 0
    return None
