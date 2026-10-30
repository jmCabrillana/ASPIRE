"""INTERNAL swap controller, model-predictive version (E46). The VLA does every motion and the release itself; the program
only sets WHERE its own chunk ends, through the closed-form action knobs at expert L0 (E42: 8 near-independent linear knobs).
Every chunk while the robot carries the object:
  1. predict the VLA's natural chunk (one extra forward pass, lever off) -> its endpoint e0 (cumulative clipped translation);
  2. the wanted endpoint w = goal - hand (x, y from the image-tracked destination; z only once within ZR of the goal:
     reference place height + Z_ABOVE - hand z; otherwise the VLA's own z);
  3. dose: knob command c = (w - e0) for x, y (and z), grip 0 (held), others 0  ->  v = P @ c added at expert L0.
Because the knobs are linear (gain ~1, cross-talk < 0.1) this is a deadbeat controller on the VLA's internal target: no
integrator, no wind-up, re-planned every chunk from the real hand position. The VLA keeps its own path shape, lift, descent
and release decision.
RELEASE: closed-form gripper knob (E44) when the hand has stayed within REL_RADIUS (xy) of the goal and below the reference
place height + 4 cm for REL_SETTLE chunks (REL_MODE=none to ablate).
Perception: SigLIP feature tracking of the reference place region (carry_handback2 / dest_swap_fb).
Env: ZR, Z_ABOVE, REL_*, CLIP (max |w - e0| per axis), PHASE (hold = after lift, latched | always_hold = from the grasp)."""
import os
from collections import deque
from pathlib import Path

import numpy as np
import torch

from steerlib import scene

DESCRIPTION = "E46 (+ COMMIT: execute the VLA's whole chunk once over the goal when it plans a release) model-predictive internal swap controller: per chunk, predict the VLA's own endpoint and dose the E42 knobs so it ends at the tracked goal (deadbeat on the internal target) + gripper-knob release"
N_ACTION_STEPS = 10
LIB = Path(__file__).resolve().parents[2]
KNOBS = os.environ.get("KNOBS", "knobs_transport_L0")
ZR = float(os.environ.get("ZR", "0.04"))
Z_ABOVE = float(os.environ.get("Z_ABOVE", "0.02"))
CLIP = float(os.environ.get("CLIP", "0.25"))
REL_MODE = os.environ.get("REL_MODE", "knob")
REL_DOSE = float(os.environ.get("REL_DOSE", "-1.5"))
REL_RADIUS = float(os.environ.get("REL_RADIUS", "0.03"))
REL_SETTLE = int(os.environ.get("REL_SETTLE", "2"))
ZCTRL = os.environ.get("ZCTRL", "1") == "1"
COMMIT = int(os.environ.get("COMMIT", "50"))          # 0 = off; else execute this many steps of the chunk once over the goal
COMMIT_R = float(os.environ.get("COMMIT_R", "0.05"))  # commit when the hand is within this of the goal (xy) ...
COMMIT_NEEDS_RELEASE = os.environ.get("COMMIT_NEEDS_RELEASE", "1") == "1"   # ... and the VLA's own chunk plans a release
STEP = 0.0095


def _twin(suite, task_id):
    for suffix in ("_swap", "_lan"):
        if suite.endswith(suffix):
            return suite[: -len(suffix)], task_id
    return suite, task_id


def setup(ctx):
    base = _twin(ctx.task.suite, ctx.task.task_id)
    r = np.load(LIB / "references" / f"{base[0]}__{base[1]}.npz", allow_pickle=False)
    f = torch.load(LIB / "directions" / f"{KNOBS}.pt")
    st = ctx.memory
    st.update(ref={k: r[k] for k in ("image", "pick", "place")}, P=f["P"].float(), layer=f["layer"], vec=None, hold=0,
              z0=None, released=None, latched=False, release=False, settled=0, grasp_xy=None,
              n_steps=ctx.vla.config.n_action_steps, commits=0)

    def hook(m, inp, out):
        if st["vec"] is None:
            return None
        return out + st["vec"].to(out.device, out.dtype)
    ctx.hook(ctx.expert_layers[f["layer"]].mlp, hook)


@torch.no_grad()
def _natural_endpoint(ctx, obs):
    """The VLA's own chunk endpoint (m) for this observation, lever off (one extra forward pass)."""
    p = ctx.policy
    batch = p.pre(p.batch(obs, ctx.instruction))
    a = p.policy.predict_action_chunk(batch)                       # (1, 50, 7) normalised
    a = np.stack([p.post(a[:, i]).squeeze(0).float().cpu().numpy() for i in range(a.shape[1])])
    return np.clip(a[:, :3], -1, 1).sum(0) * STEP, a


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
    _chunk_len(ctx, st["n_steps"])
    if not on:
        return []
    goal = np.r_[ref["place"][:2] + st["delta"][:2], ref["place"][2] + Z_ABOVE]
    e0, chunk = _natural_endpoint(ctx, obs)
    want = goal - eef
    near = np.linalg.norm(want[:2]) < ZR
    c = torch.zeros(8)
    c[0], c[1] = [float(np.clip(want[k] - e0[k], -CLIP, CLIP)) for k in (0, 1)]
    if ZCTRL and near:
        c[2] = float(np.clip(want[2] - e0[2], -0.15, 0.1))
    ok = np.linalg.norm(want[:2]) < REL_RADIUS and eef[2] < ref["place"][2] + 0.04
    st["settled"] = st["settled"] + 1 if ok else 0
    if st["settled"] >= REL_SETTLE and not st["release"] and REL_MODE == "knob":
        st["release"] = True
        ctx.log("release_lever", {"t": t, "eef": np.round(eef, 3).tolist()})
    if st["release"]:
        c[6] = REL_DOSE
    st["vec"] = st["P"] @ c
    plans_release = bool((chunk[:, 6] < 0).any())
    if COMMIT and np.linalg.norm(want[:2]) < COMMIT_R and (plans_release or not COMMIT_NEEDS_RELEASE):
        _chunk_len(ctx, COMMIT)                  # receding-horizon procrastination fix: let the VLA finish its own plan
        st["commits"] += 1
        ctx.log("commit", {"t": t, "eef": np.round(eef, 3).tolist(), "release_at": int(np.argmax(chunk[:, 6] < 0)) if plans_release else None})
    ctx.log("mpc", {"t": t, "err_cm": np.round(want * 100, 1).tolist(), "e0_cm": np.round(e0 * 100, 1).tolist(),
                    "c_cm": np.round(c[:3].numpy() * 100, 1).tolist(), "vla_open": bool((chunk[:10, 6] < 0).any())})
    return []


def _chunk_len(ctx, n):
    if ctx.vla.config.n_action_steps != n:
        ctx.vla.config.n_action_steps = n
        ctx.vla._queues["action"] = deque(ctx.vla._queues["action"], maxlen=n)


def on_end(result, ctx):
    _chunk_len(ctx, ctx.memory["n_steps"])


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
