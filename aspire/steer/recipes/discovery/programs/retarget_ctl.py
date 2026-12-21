"""Object-frame steering: run the VLA's memorised pick of the named object in the frame of that object, inside the network.
 - perception (camera image only): find the named object by template from its own training scene -> s = trained grasp point - live grasp point
 - proprio token: add W_state * s/std (the network believes the hand is where it would be in the object's training scene)
 - agentview tokens (they index the memorised scene -> target pair and disagree): attention to them is muted
 - both switch off once the object is held and lifted: the frozen VLA carries it to the basket.
 - optional: closed-form reach knob (expert L0) with feedback on the hand's xy error, for the approach.
"""
import os
import numpy as np, torch
from steerlib import objfind, wristloc, scene, attention, knobs
from steer.library import ROOT
G = lambda k, d: type(d)(os.environ.get(k, d))
GAIN, MUTE, KNOB, KZ, SIGN = G("GAIN", 1.0), G("MUTE", 1), G("KNOB", 1.0), G("KZ", 0.02), G("SIGN", 1.0)
KI, IMAX = G("KI", 0.0), G("IMAX", 0.25)
WR, GX = G("WR", 1), G("GX", -0.02)
KX = G("KX", 0.03)
PLACE, PX, PY = G("PLACE", 1.0), G("PX", 0.0), G("PY", 0.27)
KSIGN, OBJ, NOGATE = G("KSIGN", 1.0), G("OBJ", ""), G("NOGATE", 0)      # controls: opposite direction, another object, hold gate removed
ZL = G("ZL", 0.04)
ZHOLD = G("ZHOLD", 0.05)
PZ = G("PZ", 0.13)
NAMES = ["alphabet soup", "cream cheese", "salad dressing", "bbq sauce", "ketchup", "tomato sauce", "butter", "milk", "chocolate pudding", "orange juice"]


def perceive(obs, instr):
    k = next(i for i, n in enumerate(NAMES) if n in instr.lower())
    r = np.load(ROOT / "references" / f"libero_object__{k}.npz", allow_pickle=True)
    pick = r["pick"].astype(float)
    tpl = objfind.template(r["image"], scene.project(pick + objfind.FLOOR_OFF))
    c, score, _ = objfind.find(obs["agentview_image"], tpl)
    z = pick[2] + 1.0
    d = scene.backproject(c, z) - scene.backproject(tpl["center"], z)
    return pick, pick + d, score


def setup(ctx):
    M = ctx.memory
    M.update(low=False, on=True, s=None, vec=None, held=0)
    m = ctx.vla.model
    std = None

    def pre(mod, inp):
        if not M["on"] or M["s"] is None or not GAIN or M["low"]:
            return None
        x = inp[0].clone()
        x[..., :2] += torch.as_tensor(GAIN * M["s"][:2] / M["std"][:2], device=x.device, dtype=x.dtype)
        return (x,)
    ctx.hook(m.state_proj, pre, pre=True)

    def bias(L, q, k):
        if not (M["on"] and MUTE) or M["low"]:
            return None
        b = torch.zeros(q, k)
        if q == 50:
            b[:, :64] = -30.
        else:
            b[64:, :64] = -30.
        return b
    if MUTE:
        attention.patch_ctx(m.__class__ and ctx, bias)
    if KNOB:
        M["KT"] = knobs.load("transport", 0, "early")
        K = M["K"] = knobs.load("reach", 0, "early")
        if G("RAND", 0):                         # control: random directions with the same norm as each knob column
            g = torch.Generator().manual_seed(int(G("RAND", 0)))
            for k in ("K", "KT"):
                P = M[k]["P"]; R = torch.randn(P.shape, generator=g); M[k]["P"] = R / R.norm(dim=0) * P.norm(dim=0)
        knobs.install(ctx, K["layer"] if "layer" in K else 0, lambda: M["vec"])


def _std(ctx, obs):
    p = ctx.policy
    a = p.pre(p.batch(obs, ctx.instruction))["observation.state"][0, :3]
    o = dict(obs); o["robot0_eef_pos"] = np.asarray(obs["robot0_eef_pos"]) + 0.1
    b = p.pre(p.batch(o, ctx.instruction))["observation.state"][0, :3]
    return (0.1 / (b - a)).cpu().numpy()


def program(t, obs, internals, ctx):
    M = ctx.memory
    hand, f = np.array(obs["robot0_eef_pos"]), float(obs["robot0_gripper_qpos"][0])
    if M["s"] is None:
        named = OBJ or ctx.instruction
        pick, live, score = perceive(obs, named)
        M["std"], M["live"], M["agent"], M["pick"] = _std(ctx, obs), live.copy(), live.copy(), pick
        name = next(n for n in NAMES if n in named.lower())
        M["wt"] = np.load(ROOT / "knowledge" / "object_templates.npz", allow_pickle=True)[name].item()["wrist"]
        M["s"] = M["s0"] = SIGN * (pick - live)
        ctx.log("perceive", dict(pick=pick, live=live, score=score))
    M["low"] = hand[2] < ZL
    if M["on"] and WR and hand[2] > 0.15:
        xy, c, _ = wristloc.locate(obs, M["wt"])
        if c > 0.65 and np.linalg.norm(xy - M["agent"][:2]) < 0.08:
            M["live"][:2] = xy + [GX, 0.0]
            M["s"] = M["s0"] = SIGN * (M["pick"] - M["live"])
            ctx.log("wrist", dict(live=M["live"], c=c))
    if M["on"]:
        M["held"] = M["held"] + 1 if (M.get("cmd", -1) > 0 and 0.004 < f < 0.034 and hand[2] > 0.05) else 0
        if M["held"] >= 1:
            M["on"] = False
    elif f > 0.036 or f < 0.004:
        M["on"] = True if hand[1] < 0.15 else False
    if KI and M["on"] and t > 1:
        M["i"] = np.clip(M.get("i", np.zeros(2)) + KI * (hand - M["live"])[:2], -IMAX, IMAX)
        M["s"] = M["s0"] + np.r_[M["i"], 0]
    if KNOB:
        e = KSIGN * (pick_goal(M) - hand)[:2]
        near = hand[2] < KZ
        if M["on"]:
            zh = -ZHOLD if (hand[2] < 0.025 and f > 0.034) else 0.0      # let the fingers close before the lift
            M["vec"] = (knobs.vector(M["K"], z10=zh) if zh else None) if near else knobs.vector(M["K"], x10=KNOB * float(np.clip(e[0], -.08, .08)), y10=KNOB * float(np.clip(e[1], -.08, .08)))
        elif PLACE and 0.004 < f < 0.036 and hand[2] > PZ:            # holding: same knob, toward the trained place point
            e = np.array([PX, PY]) - hand[:2]
            M["vec"] = knobs.vector(M["KT"], x10=PLACE * float(np.clip(e[0], -.08, .08)), y10=PLACE * float(np.clip(e[1], -.08, .08)), z10=float(np.clip(0.19 - hand[2], 0, .04)) if hand[1] < 0.2 else 0.0)
        else:
            M["vec"] = None
    ctx.log("c", dict(on=M["on"], hand=hand, f=f))
    return []


def pick_goal(M):
    return M["live"] + np.array([KX, 0, 0])      # hover slightly ahead: the memorised descent retracts ~2 cm


def on_step(t, obs, action, ctx):
    ctx.memory["cmd"] = float(action[6])
