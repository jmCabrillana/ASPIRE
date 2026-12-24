"""ATLAS REACH (12 neurons: the 4-neuron spatial-scene sets x.k4, y.k4, z.k4, push <= 6 RMS, per-axis clipping) (final test of the ATLAS run): general_reach's phase logic, with the actuator REPLACED by atlas entries only:
 actuator     atlas sparse in-range expert-MLP unit sets (this run: write.inrange.*), loaded from library/atlas/measured/actuator.json:
              per axis (x10, y10, z10 [, grip]) a few named neurons pushed by <= PUSH x their RMS; a 3x3 (4x4) solve removes cross-talk.
 belief       heads.proprio_anchor (proprio token re-anchored) + vote.place (agentview vote muted while reaching), both atlas entries.
 If the axis budget saturates, the command is clipped (logged as 'sat').
--- original header ---
GENERAL REACH (R15): one reach-and-grasp steering program for any known object (R12/R13 generalised). No training, no per-object constants.
 perception   floorfind (every known object competes for every place in the first agentview frame) + calibrated floor camera -> object centre
 set-point    xy = object centre; z = grasp height of the object's own trained scene (reference pick z)
 actuation    expert-L0 'early' knobs (x10, y10, z10, grip): the VLA's own predicted next 10 steps are read first, only the missing motion is added
 belief       proprio token shifted to the object's trained-scene frame, agentview muted, while reaching (R12)
 phases       reach above -> descend -> hold still while the VLA closes -> lift -> carry -> the VLA releases"""
import os, json, re
import numpy as np, torch
from steerlib import floorfind, floorcam, wristcam, objects, attention, knobs
from steer.library import ROOT
C = dict(ACT="actuator_k4.json", PUSH=6.0, SHIFT=1.0, MUTE=1, SELF=1, HOVER=0.09, VMAX=0.08, SAFE=0.20, PX=0.0, PY=0.27, RIM=0.165, CTRL="", GRIP=1, WRIST=1, ZS=1, EX=0.0, EY=0.0)
for k, v in json.loads(os.environ.get("GEN", "{}")).items():
    assert k in C; C[k] = v
N_ACTION_STEPS = 10
GA, GB = np.array([.0100, .0117, .0116]), np.array([.0080, .0045, .0030])       # arm response in m per action unit (fitted on dev traces)


def perceive(obs, instr):
    T = objects.load_templates(); n = objects.object_name(re.sub(r"pick (?=the )", "pick up ", instr.lower()))
    V = np.load(ROOT / "knowledge" / "object_views.npz", allow_pickle=True)
    r, *_ = floorfind.locate_bank(objects.view(obs["agentview_image"]), {a: list(V[a]) for a in V.files}, T=T)
    k = [x for x in T if x[0] != "_"].index(n); t = T[n]
    ref = np.load(ROOT / "references" / f"libero_object__{k}.npz")["pick"].astype(float)
    pick = np.r_[(ref[:2] + t["xy_grasp"]) / 2, ref[2]]                           # the two stored records of the trained grasp point
    off = pick[:2] - floorcam.ground(t["u"], t["v"])                               # grasp point relative to the template's floor point
    off[1] = 0.                                                                    # laterally: the visible centre (the wrist view refines it)
    return n, pick, r[n]["xy"] + off, off, r[n]


def setup(ctx):
    M = ctx.memory; M.update(goal=None, vec=None, s=np.zeros(2), mute=False, phase="reach", closing=0, last=[np.zeros(3)] * 3, stuck=0, zprev=None)
    stats = next(s.stats for s in ctx.policy.pre.steps if getattr(s, "stats", None))["observation.state"]
    std = np.asarray(torch.as_tensor(stats["std"]).cpu()).ravel()[:2]

    def pre(mod, inp):
        if not np.any(M["s"]):
            return None
        x = inp[0].clone(); x[..., :2] += torch.as_tensor(M["s"] / std, device=x.device, dtype=x.dtype); return (x,)
    ctx.hook(ctx.vla.model.state_proj, pre, pre=True)

    def bias(L, q, k):
        if not M["mute"]:
            return None
        b = torch.zeros(q, k); b[slice(None) if q == 50 else slice(64, None), :64] = -30.; return b
    if C["MUTE"]:
        attention.patch_ctx(ctx, bias)
    M["KR"] = M["KT"] = None
    A = json.load(open(ROOT / "atlas" / "measured" / C["ACT"])); M["A"] = A; M["D"] = None
    M["ax"] = A["axes"]; M["Msig"] = np.array(A["M"])                          # (n_axes, n_axes): feature change (m) per unit scale of each axis set
    def mk(L):
        def pre(mod, inp):
            D = M["D"]
            if D is None or L not in D: return None
            return (inp[0] + D[L].to(inp[0].device, inp[0].dtype),)
        return pre
    for L in sorted({u[0] for a in A["axes"] for u in A["sets"][a]}):
        ctx.hook(ctx.expert_layers[L].mlp.down_proj, mk(L), pre=True)


def steer(ctx, obs, K, want, grip=None, own=None):
    """vector that makes the next 10 steps move by `want` (None = leave that axis to the VLA)."""
    M = ctx.memory; c = knobs.features(own) if own is not None else dict(x10=0, y10=0, z10=0, grip=0)
    coast = np.sum(M["last"], 0)                                                   # hand motion = GA * sum(actions) + GB * (coasting)
    want = [None if w is None else (w - GB[i] * coast[i]) / GA[i] * knobs.STEP for i, w in enumerate(want)]
    cmd = {k: float(np.clip(w - c[k], -.12, .12)) for k, w in zip(("x10", "y10", "z10"), want) if w is not None}
    if grip is not None:
        cmd["grip"] = float(np.clip(grip - c["grip"], -2, 2))
    if C["PUSH"] <= 0:                                                           # ablation: actuator off (belief entries only)
        M["D"] = None; ctx.log("cmd", dict(cmd, sat=0, push=0)); return
    A = M["A"]; want_v = np.array([cmd.get(a, 0.) for a in M["ax"]])
    sc = np.linalg.solve(M["Msig"], want_v)                                      # unit scale per axis set (1 = the set at its fitted push)
    pk = np.array([max(abs(c) for c in A["coef"][a]) * A["B"] for a in M["ax"]])  # push (x RMS) of each set at scale 1
    sat = float(np.max(np.abs(sc) * pk / C["PUSH"])); lim_ = C["PUSH"] / pk
    sc = np.clip(sc, -lim_, lim_)                                                # bound PER AXIS: a saturated z no longer shrinks x and y
    if C["CTRL"] == "neg": sc = -sc
    D = {}
    for a, s_ in zip(M["ax"], sc):
        for (L, n), c in zip(A["sets"][a], A["coef"][a]):
            val = float(s_ * c * A["B"] * A["rms"][f"{L}.{n}"])
            if C["CTRL"] == "shuf": n = (n * 7919 + 13) % 2048                     # control: same layers and push, other units
            D.setdefault(L, torch.zeros(2048))[n] += val
    M["D"] = D; M["vec"] = 1; ctx.log("cmd", dict(cmd, sat=round(sat, 2), push=round(float(np.max(np.abs(sc) * pk)), 2)))


def program(t, obs, internals, ctx):
    M = ctx.memory; hand, f = np.array(obs["robot0_eef_pos"], float), float(obs["robot0_gripper_qpos"][0])
    if M["goal"] is None:
        n, pick, xy, rad, d = perceive(obs, ctx.instruction)
        M.update(goal=xy + [C["EX"], C["EY"]], pick=pick, pz=max(pick[2], .008))
        sh, sc, _ = floorfind.basket(objects.view(obs["agentview_image"]), objects.load_templates())
        M["place"] = np.array([C["PX"], C["PY"]]) + (sh if sc > .8 and np.hypot(*sh) > .03 else 0)
        ctx.log("basket", dict(shift=sh, score=sc, place=M["place"]))
        ctx.log("perceive", dict(name=n, live=xy, pick=pick, off=rad, score=d["score"], u=d["u"], v=d["v"]))
    if C["WRIST"] and M["phase"] == "reach" and np.hypot(*(M["goal"] - hand[:2])) < .06 and hand[2] > M["pz"] + .03 and M["closing"] == 0:
        b = wristcam.blob(obs, M["goal"], M["pz"] + .02)                            # finger axis: the object's midline as the wrist sees it
        if b is not None and b[1] < .09:
            ax = wristcam.cam(obs)[1][:2, 1]; ax = ax / np.linalg.norm(ax); d = float((b[0] - M["goal"]) @ ax)
            seen = abs(d) < .025 or (abs(d) < .05 and abs(d - M.get("dlast", 9.)) < .006)   # a larger correction needs two agreeing views
            M["dlast"] = d
            if seen:
                M["goal"] = M["goal"] + d * ax
            ctx.log("wrist", dict(d=d, w=b[1]))
    pz, e = M["pz"], M["goal"] - hand[:2]; dist = np.hypot(*e); shut = M["closing"] > 0
    # phase
    if M["phase"] == "close" and not shut:
        M["phase"] = "reach"
    if M["phase"] in ("reach", "close") and shut:
        M["phase"] = "close"
        if M["closing"] >= 5 and f > .003:
            M["phase"] = "lift"
    if M["phase"] in ("lift", "carry") and f < .003:
        M["phase"] = "open"; M["pz"] = max(.008, M["pick"][2] - .02)                # empty: go up, open, try again 2 cm lower
    if M["phase"] == "close" and M["closing"] >= 5 and f <= .003:
        M["phase"] = "open"; M["pz"] = max(.008, M["pick"][2] - .02)
    if M["phase"] == "lift" and hand[2] > pz + .06:
        M["phase"] = "carry"
    if M["phase"] == "carry" and f > .037 and not shut:
        M["phase"] = "open"                                                   # released but not finished: look again
    if (M["phase"] == "open" and f > .037 and hand[2] > min(pz + .07, .2)):
        M["phase"] = "reach"
    ph = M["phase"]; M["vec"] = None; M["D"] = None
    M["mute"] = ph in ("reach", "close", "open"); M["s"] = C["SHIFT"] * (M["pick"][:2] - M["goal"]) if M["mute"] else np.zeros(2)
    own = knobs.predict(ctx, obs) if C["SELF"] else None
    lim = lambda x: x * min(1., C["VMAX"] / max(1e-6, np.hypot(*x)))
    if ph in ("reach", "close"):
        xy = lim(e)
        if ph == "close":
            wz, g = float(np.clip(pz - hand[2], -.02, .02)), 1.0
        else:
            low = hand[2] < pz + .035
            ok = abs(e[1]) < (.012 if low else .008) and abs(e[0]) < (.02 if low else .015)
            if not ok:                                                              # above the object (clear of the neighbours when far)
                hz = max(pz + C["HOVER"], C["SAFE"]) if dist > .06 else pz + C["HOVER"]
                wz, g = float(np.clip(hz - hand[2], -.06, .06)), -1.0
            else:
                wz, g = float(np.clip(pz - hand[2], -.07, .06)), (1.0 if abs(hand[2] - pz) < .015 else None)
                if M["zprev"] is not None and M["zprev"] - hand[2] < .008 and hand[2] - pz > .015:
                    M["stuck"] += 1                                                 # commanded down, not moving: resting on something
                    if M["stuck"] >= 2:
                        M["phase"], M["stuck"] = "open", 0
                M["zprev"] = hand[2]
            if not ok:
                M["zprev"], M["stuck"] = None, 0
                if M.get("down"):                                                   # pushed off the line while going down: twice -> look again
                    M["aborts"] = M.get("aborts", 0) + 1
                    if M["aborts"] >= 2:
                        M["phase"], M["aborts"] = "open", 0
            M["down"] = ok and hand[2] - pz > .015
        steer(ctx, obs, M["KR"], (xy[0], xy[1], wz if C["ZS"] else None), g if C["GRIP"] else None, own)   # ZS=0, GRIP=0: height and closing left to the VLA
    elif ph == "open":
        n, _, xy, _, d = perceive(obs, ctx.instruction)                              # look again: the object may have been displaced
        if d["score"] > 1.1:
            M["goal"] = xy
        ctx.log("again", dict(xy=xy, score=d["score"]))
        steer(ctx, obs, M["KR"], (0., 0., float(np.clip(pz + C["HOVER"] - hand[2], 0, .06))), -1.0, own)
    elif ph == "lift":
        steer(ctx, obs, M["KT"], (0., 0., .06), 1.0, own)
    elif ph == "carry":
        zc = max(.21, C["RIM"] + max(M["pick"][2], .008)); g = M["place"] - hand[:2]; over = np.hypot(*g) < .04
        if not over:
            w = lim(g) if hand[2] > zc - .05 else lim(g) * .3
            steer(ctx, obs, M["KT"], (w[0], w[1], float(np.clip(zc - hand[2], -.03, .07))), 1.0, own)
        else:
            steer(ctx, obs, M["KT"], (g[0], g[1], -.03), -1.0, own)
    ctx.log("c", dict(ph=ph, hand=hand, f=f, e=e, own=None if own is None else [round(float(v), 3) for v in list(knobs.features(own).values())[6:11]]))
    return []


def on_step(t, obs, action, ctx):
    M = ctx.memory; M["closing"] = M["closing"] + 1 if action[6] > 0 else 0
    M["last"] = M["last"][1:] + [np.clip(np.asarray(action[:3], float), -1, 1)]
