"""MECHANISM TEST (session 7, target 2): RE-ANCHOR the proprio circuit (E121b: expert L1 KV group 3, L3 groups 1 and 3 read 'hand at
my memorised place' from the state token; E122: subtracting it makes hovering worse). While holding, the state token's prefix
key/value read by the expert at L1 and L3 is shifted by -J . delta (J = Jacobian of those K/V w.r.t. eef x, y, measured by finite
differences on the first frame; delta = plate displacement from image tracking, as dest_swap_kb): the expert believes the hand is
delta away from where it is, so its own memorised carry AND descent land on the moved plate. No action edits, no lever (LEVER=1
adds dest_swap_kb's open-loop knob too). Env: LAYERS (1,3), GAIN (1.0), LEVER (0)."""
import os
from pathlib import Path

import numpy as np
import torch

from steerlib import scene, knobs

LIB = Path(__file__).resolve().parents[2]
LAYERS = [int(x) for x in os.environ.get("LAYERS", "1,3").split(",")]
GAIN = float(os.environ.get("GAIN", "1.0"))
LEVER = os.environ.get("LEVER", "0") == "1"
MODE = os.environ.get("MODE", "linear")      # linear: -J.delta | exact: state K/V from a pass with eef - delta (each chunk) [ASTRA test]
N_ACTION_STEPS = 10
DESCRIPTION = f"[{MODE}] re-anchor state K/V at expert L{LAYERS} by -J.delta while holding (gain {GAIN}, lever {LEVER})"


def _twin(suite):
    for s in ("_swap", "_lan"):
        if suite.endswith(s):
            return suite[: -len(s)]
    return suite


def setup(ctx):
    st = ctx.memory
    r = np.load(LIB / "references" / f"{_twin(ctx.task.suite)}__{ctx.task.task_id}.npz")
    st.update(ref={k: r[k] for k in ("image", "place")}, hold=0, z0=None, released=None, on=False, shift=None, cap=None)
    st["K"] = knobs.load("transport", 0)

    for L in LAYERS:
        for nm in ("k", "v"):
            mod = ctx.expert_layers[L].self_attn.k_proj if nm == "k" else ctx.expert_layers[L].self_attn.v_proj

            def pre(m, inp, L=L, nm=nm):
                x = inp[0]
                if x.shape[1] < 2:
                    return None
                if st["cap"] is not None:
                    st["cap"].setdefault((L, nm), x[0, -1].float().clone())
                if st["shift"] is None or not st["on"]:
                    return None
                x = x.clone()
                x[0, -1] = x[0, -1] + st["shift"][(L, nm)].to(x.device, x.dtype)
                return (x,)
            ctx.hook(mod, pre, pre=True)
    if LEVER:
        knobs.install(ctx, 0, lambda: st.get("vec") if st["on"] else None)


def _state_kv(ctx, obs):
    st = ctx.memory
    st["cap"] = {}
    knobs.predict(ctx, obs)
    c, st["cap"] = st["cap"], None
    return c


def program(t, obs, internals, ctx):
    st = ctx.memory
    if st["shift"] is None:
        ref = st["ref"]
        F_ref = scene.patch_features(ctx.vla, ref["image"]); F_live = scene.patch_features(ctx.vla, obs["agentview_image"])
        u = scene.project(ref["place"]); u = np.asarray(u).reshape(-1)[:2] if np.ndim(u) > 1 else u
        m = scene.region(F_ref, u, tau=0.3, radius=4)
        duv, s, s0 = scene.track(F_ref, m, F_live)
        d = (scene.backproject(u + duv, ref["place"][2]) - scene.backproject(u, ref["place"][2]))[:2]
        J = {}
        for ax in (0, 1):
            cs = []
            for sgn in (-1, 1):
                ob = dict(obs); e = np.array(obs["robot0_eef_pos"], dtype=np.float64).copy(); e[ax] += sgn * 0.08
                ob["robot0_eef_pos"] = e
                cs.append(_state_kv(ctx, ob))
            for key in cs[0]:
                J.setdefault(key, []).append((cs[1][key] - cs[0][key]) / 0.16)
        st["shift"] = {k: -GAIN * (v[0] * d[0] + v[1] * d[1]) for k, v in J.items()}
        st["delta"] = np.asarray(d)
        st["vec"] = knobs.vector(st["K"], x=d[0], y=d[1])
        ctx.log("place", {"delta_cm": np.round(d * 100, 1).tolist(), "score": round(s, 3)})
    on = st["hold"] >= 5 and st["z0"] is not None and obs["robot0_eef_pos"][2] > st["z0"] + 0.03
    on = (on or st["on"]) and st["released"] is None and st["hold"] > 0
    if on and not st["on"]:
        ctx.log("reanchor_on", {"t": t})
    if on and MODE == "exact":
        st["on"] = False                                   # capture the counterfactual pass unshifted
        ob = dict(obs); e = np.array(obs["robot0_eef_pos"], dtype=np.float64).copy(); e[:2] -= GAIN * st["delta"]
        ob["robot0_eef_pos"] = e
        cf = _state_kv(ctx, ob); real = _state_kv(ctx, obs)
        st["shift"] = {k: cf[k] - real[k] for k in cf}
    st["on"] = on
    return []


def on_step(t, obs, action, ctx):
    st = ctx.memory
    q = float(obs["robot0_gripper_qpos"][0]); eef = np.asarray(obs["robot0_eef_pos"])
    if 0.0005 < q < 0.03:
        st["hold"] += 1
        if st["hold"] == 1:
            st["z0"] = eef[2]
    elif st["hold"] >= 10 and st["released"] is None:
        st["released"] = eef.round(3).tolist(); ctx.log("release", {"t": t, "eef": st["released"]})
    if q >= 0.03 and st["released"] is None:
        st["hold"] = 0
    return None
