"""PHASE-GATED CLOSED-FORM EDIT (session 4): adapter_pg.py where the COMPOSITE (training-free weight edit, E71) is applied only after
the frozen VLA has grasped and lifted (true hold >= HOLD_ON steps), like the place-memory adapters (E72, E77). Default: no adapter.
PHASE-GATED DESTINATION ADAPTER (session 4): adapter_ra.py with the adapter switched on only after the frozen VLA has grasped AND
lifted (held for HOLD_ON steps). E72: a foreign destination adapter attached from the start makes the bowl slip during the lift
(swap 8: 7-9/10 lost vs 0/10 frozen). Original doc:
ADAPTER x RELEASE ASSIST (steering x adapter, internal gate). A self-distilled adapter (E50) decides WHERE; the program
fires the closed-form gripper knob (E44, expert L0) WHEN the VLA's own plan shows receding-horizon procrastination (E47):
while holding, after the transport (hand > 10 cm from the grasp point), with the hand stalled (< STALL m over the last chunk),
the VLA's predicted chunk (one extra forward pass, knob off) shows no countdown of the planned release (release_at,
50 = none planned; STRICT=1 requires a planned release)
(release_at now >= previous - COUNTDOWN) for K consecutive re-plans -> gripper knob REL_DOSE from then on. No tracking, no
reference: the gate reads only the VLA's own plan and the proprio state.
Env: RA_ADAPTER (library/adapters/<name>; 'none' = no adapter), K, STALL, COUNTDOWN, REL_DOSE, RA (1 = assist on; 0 = log only)."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from steer import lora
from steerlib import knobs

DESCRIPTION = "adapter (WHERE) + release assist: gripper knob fired when the VLA's own planned release stops counting down while the hand stalls after the transport"
N_ACTION_STEPS = 10
AD = Path(__file__).resolve().parents[2] / "adapters"
NAME = os.environ.get("RA_ADAPTER", "kbdistil2_swap4_expert")
K = int(os.environ.get("K", "2"))
STALL = float(os.environ.get("STALL", "0.015"))
COUNTDOWN = float(os.environ.get("COUNTDOWN", "5"))
REL_DOSE = float(os.environ.get("REL_DOSE", "-1.5"))
RA = os.environ.get("RA", "1") == "1"
PHASE_GATE = os.environ.get("PHASE_GATE", "1") == "1"   # adapter OFF until the object is held for HOLD_ON steps (lifted)
HOLD_ON = int(os.environ.get("HOLD_ON", "20"))
CF_GATE = os.environ.get("CF_GATE", "1") == "1"
LEVER = os.environ.get("LEVER", "0") == "1"     # feedback lever toward the plate found by the place-memory keys (E76), as place_bank2
FB, ZP, CLIP, REL_RADIUS = 0.5, 0.95, 0.2, 0.03   # 1 = the composite (closed-form edit) is applied only after the lift
STRICT = os.environ.get("STRICT", "0") == "1"
ASSIST = os.environ.get("ASSIST", "release")   # release = gripper knob; descend = z knob (lower the endpoint by DZ)
DZ = float(os.environ.get("DZ", "-0.08"))
PLANCHECK = os.environ.get("PLANCHECK", "1") == "1"   # 0 = gate on stall only (no extra forward pass)   # 1 = require a planned release (< 50) in both plans (v1)


def setup(ctx):
    st = ctx.memory
    st.update(vec=None, hold=0, grasp_xy=None, released=None, prev=None, prev_rel=None, frozen=0, fire=False,
              K=knobs.load("transport", 0), adapters=[])
    if NAME != "none":
        meta = json.loads((AD / f"{NAME}.json").read_text())
        ad = lora.attach(ctx.policy, targets=tuple(meta["targets"]), where=meta["where"], rank=meta["rank"])
        lora.load(ad, AD / f"{NAME}.pt")
        st["adapters"] = [ad]
        st["B0"] = [m.B.data.clone() for _, _, m in ad.slots]
        if PHASE_GATE:                           # adapter OFF until the object is held (phase switching, like an AdapterBank)
            for _, _, m in ad.slots:
                m.B.data.zero_()
    if os.environ.get("COMPOSITE") and not CF_GATE:   # optional composite (e.g. a closed-form weight edit, E71) for the episode
        from steer.composite import Composite
        Composite.load(Path(__file__).resolve().parents[2] / "composites" / f"{os.environ['COMPOSITE']}.pt").apply(ctx)
    knobs.install(ctx, 0, lambda: st["lever_vec"] if st.get("lever_vec") is not None else st["vec"])
    ctx.log("ra", {"adapter": NAME, "assist": RA, "composite": os.environ.get("COMPOSITE")})


def program(t, obs, internals, ctx):
    st = ctx.memory
    if PHASE_GATE and st["adapters"] and not st.get("ad_on") and st["hold"] >= HOLD_ON:
        for (_, _, m), b in zip(st["adapters"][0].slots, st["B0"]):
            m.B.data.copy_(b)
        st["ad_on"] = True
        ctx.log("adapter_on", {"t": t})
    if LEVER and "goal" not in st:               # plate search on the first frame (policy's SigLIP features, stored plate keys)
        from scipy import ndimage
        from steerlib import scene
        keys = np.load(AD / "place_keys.npy", allow_pickle=True).item()
        Kp = np.stack([m["key"] for m in keys.values()]).mean(0); Kp /= np.linalg.norm(Kp)
        F = scene.patch_features(ctx.vla, obs["agentview_image"])
        box = ndimage.uniform_filter(F, size=(3, 3, 1), mode="nearest"); box /= np.linalg.norm(box, axis=-1, keepdims=True)
        s = box @ Kp; s[:6] = -1
        r, c = np.unravel_index(np.argmax(s), s.shape)
        st["goal"] = scene.backproject((c * 8 + 4, r * 8 + 4), ZP)[:2]
        ctx.log("goal", np.round(st["goal"], 3).tolist())
    if CF_GATE and os.environ.get("COMPOSITE") and not st.get("cf_on") and st["hold"] >= HOLD_ON:
        from steer.composite import Composite
        Composite.load(Path(__file__).resolve().parents[2] / "composites" / f"{os.environ['COMPOSITE']}.pt").apply(ctx)
        st["cf_on"] = True
        ctx.log("composite_on", {"t": t})
    eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
    prev, st["prev"] = st["prev"], eef.copy()
    if (LEVER and st["hold"] >= 5 and st["grasp_xy"] is not None and st["released"] is None and eef[2] < ZP + 0.08
            and np.linalg.norm(eef[:2] - st["grasp_xy"]) > 0.10):
        err = st["goal"] - eef[:2]
        st["dose"] = np.clip(st.get("dose", np.zeros(2)) + FB * err, -CLIP, CLIP)
        cmd = {"x": float(st["dose"][0]), "y": float(st["dose"][1])}
        if st["fire"] or st.get("lever_z"):
            st["lever_z"] = True; cmd["z"] = DZ
        st["settled"] = st.get("settled", 0) + 1 if (np.linalg.norm(err) < REL_RADIUS and eef[2] < ZP + 0.03) else 0
        if st["settled"] >= 2:
            st["rel"] = True
        if st.get("rel"):
            cmd["grip"] = REL_DOSE
        st["lever_vec"] = knobs.vector(st["K"], **cmd)
        ctx.log("fb", {"t": t, "err_cm": np.round(err * 100, 1).tolist()})
    if st["fire"]:
        return []
    st["vec"] = None
    if st["hold"] < 5 or st["released"] is not None or st["grasp_xy"] is None:
        st["prev_rel"] = None; st["frozen"] = 0
        return []
    moved = np.linalg.norm(eef[:2] - st["grasp_xy"]) > 0.10
    stalled = prev is not None and np.linalg.norm(eef - prev) < STALL
    if not moved:
        return []
    if PLANCHECK:
        r = knobs.features(knobs.predict(ctx, obs))["release_at"]
        pr, st["prev_rel"] = st["prev_rel"], r
        frozen = pr is not None and r >= pr - COUNTDOWN and (not STRICT or (r < 50 and pr < 50))   # no countdown
    else:
        r, frozen = None, True
    st["frozen"] = st["frozen"] + 1 if (frozen and stalled) else 0
    ctx.log("plan", {"t": t, "release_at": r, "stalled": bool(stalled), "frozen": st["frozen"]})
    if st["frozen"] >= K and RA:
        st["fire"] = True
        st["vec"] = knobs.vector(st["K"], grip=REL_DOSE) if ASSIST == "release" else knobs.vector(st["K"], z=DZ)
        ctx.log("release_assist", {"t": t, "eef": np.round(eef, 3).tolist()})
    return []


def on_step(t, obs, action, ctx):
    st = ctx.memory
    q = float(obs["robot0_gripper_qpos"][0])
    eef = np.asarray(obs["robot0_eef_pos"])
    if 0.0015 < q < 0.03:
        st["hold"] += 1
        if st["hold"] == 1:
            st["grasp_xy"] = eef[:2].copy()
    elif st["hold"] >= 10 and st["released"] is None:
        st["released"] = eef.round(3).tolist()
        st["vec"] = None; st["fire"] = False
        ctx.log("release", {"t": t, "eef": st["released"]})
    if q >= 0.03 and st["released"] is None:
        st["hold"] = 0
    return None


def on_end(result, ctx):
    for a in ctx.memory.get("adapters", []):
        lora.detach(ctx.policy, a)
