"""REFRAME: move the VLA's reference frame, not its action. The moved object is found in the first agentview frame; its offset d
from the trained place becomes ONE constant vector W[:, xyz] @ (-s/std) added to the proprioception token (output of state_proj),
so the network believes its hand is at h - s and its own memorised reach, descent and grasp play out around the new place.
Gate: on from the start until the object is held and lifted, then faded out, so the carry to the (unmoved) basket is natural.
The observation itself is untouched; every action is the VLA's own output."""
import numpy as np
import torch

from steerlib import knobs, objects, objid, scene
from pathlib import Path

DESCRIPTION = "frame shift of the proprioception token by the image-found object offset until the grasp"
N_ACTION_STEPS = 10
LIB = Path(__file__).resolve().parents[2]
CFG = dict(S=0.0, KI=0.0, KZ=0.15, RAMP=40, LIFT=0.04, KN=0.0, ROT=0.0, REFINE=0.0, DGAIN=1.0, OFFX=0.0, OFFY=0.0, KE=1.0, IT=2, VMAX=0.09, WR=1, ZF=0.0, PROF=1, CARRY=1.0, DROP=-0.035, ZT=0.13, HZ=0.105, PX=0.02, STALL=1, CTRL="")


def world(uv, z=0.05):
    """agentview view-pixel -> floor-scene (x, y) at height z (fixed camera model)."""
    return scene.backproject((255 - uv[0], 255 - uv[1]), z + 1.0)[:2]


def wrist_est(obs, T, ho=0.06):
    """Hand (x, y) at which the wrist camera would see the object where the trained successes saw it at this height.
    Both trained wrist views of the object (hover, low) are searched at several scales. Returns (xy, score)."""
    import cv2
    img = objects.view(obs["robot0_eye_in_hand_image"])[:208].astype(np.float32)
    h = np.asarray(obs["robot0_eef_pos"], float); w, l = T["wrist"], T["wrist_low"]
    best = (-1, 0, 0)
    for t in (w, l):
        for sc in (.6, .75, .9, 1., 1.15, 1.35):
            p = cv2.resize(t["patch"], None, fx=sc, fy=sc).astype(np.float32)
            r = cv2.matchTemplate(img, p, cv2.TM_CCOEFF_NORMED)
            y, x = np.unravel_index(int(np.argmax(r)), r.shape)
            if r[y, x] > best[0]:
                best = (float(r[y, x]), x + t["cx"] * sc, y + t["cy"] * sc)
    eu, ev = (np.interp(h[2], [l["z"], w["z"]], [l[k], w[k]]) for k in "uv")
    k = objects.wrist_k(h[2], ho)
    return h[:2] + np.array([(ev - best[2]) / k, -(eu - best[1]) / k]), best[0]


def setup(ctx):
    m = ctx.memory
    b = ctx.task.suite.removesuffix("_swap")
    r = np.load(LIB / "references" / f"{b}__{ctx.task.task_id}.npz")
    m.update(place=r["place"].copy(), pick=r["pick"].copy(), img=r["image"], d=None, s=np.zeros(2), closing=0, held=False, zmin=9., t_rel=None, vec=None)
    stats = next(s.stats for s in ctx.policy.pre.steps if getattr(s, "stats", None))["observation.state"]
    m["std"] = torch.as_tensor(np.asarray(torch.as_tensor(stats["std"]).cpu()).ravel()[:3], dtype=torch.float32)
    proj = ctx.vla.model.state_proj

    def frame(mod, inp, out):
        s = m["s_now"]
        if not np.any(s):
            return None
        W = mod.weight[:, :2]
        return out + (W @ torch.tensor(-s / m["std"][:2].numpy(), dtype=W.dtype, device=W.device)).to(out.dtype)
    m["s_now"] = np.zeros(2)
    ctx.hook(proj, frame)
    if CFG["KE"]:
        m["E"] = knobs.load("reach", 0, "early"); m["C"] = knobs.load("transport", 0, "early")
        knobs.install(ctx, m["E"]["layer"], lambda: m["vec"])
    if CFG["KN"]:
        m["K"] = knobs.load("reach", 0)
        knobs.install(ctx, m["K"]["layer"], lambda: m["vec"])


def program(t, obs, internals, ctx):
    m = ctx.memory
    eef = np.asarray(obs["robot0_eef_pos"], float)
    if m["d"] is None:
        T = objects.load_templates(); n = objects.object_name(ctx.instruction)
        a = objid.locate_competitive(objects.view(m["img"]), T, n)
        b = objid.locate_competitive(objects.view(obs["agentview_image"]), T, n)
        d = world(b[:2]) - world(a[:2])
        m["d"] = CFG["DGAIN"] * d + np.array([CFG["OFFX"], CFG["OFFY"]]) if np.hypot(*d) > .03 else np.zeros(2)
        a_ = np.radians(CFG["ROT"]); m["d_used"] = np.array([[np.cos(a_), -np.sin(a_)], [np.sin(a_), np.cos(a_)]]) @ m["d"]
        m["s"] = CFG["S"] * m["d_used"]
        m["T"], m["est"] = T[n], []
        ctx.log("d_cm", (m["d"] * 100).round(1).tolist())
    near = m["t_rel"] is not None and np.hypot(*(m["place"][:2] - eef[:2])) < .04
    still = m.get("last") is not None and np.linalg.norm(eef - m["last"]) < .012
    m["stall"] = m.get("stall", 0) + 1 if CFG["STALL"] and near and (still or m.get("stall", 0)) else 0
    m["last"] = eef.copy()
    goal0 = m["pick"][:2] + m["d_used"]
    if CFG["WR"] and np.any(m["d"]) and m["t_rel"] is None and eef[2] > 0.075 and float(obs["robot0_gripper_qpos"][0]) > .037:
        e, sc = wrist_est(obs, m["T"])
        if sc > 0.66 and np.hypot(*(e - goal0)) < 0.08:
            m["est"].append(e)
            ctx.log("wrist", {"xy_cm": (e * 100).round(1).tolist(), "score": round(sc, 2)})
    goal = np.median(m["est"][-5:], axis=0) if m["est"] else goal0
    if m["t_rel"] is None:
        k = 1.0
        if CFG["KI"] and eef[2] < m["pick"][2] + CFG["KZ"] and m["closing"] == 0:
            m["s"] = np.clip(m["s"] + CFG["KI"] * (goal - eef[:2]), m["d_used"] - .15, m["d_used"] + .15)
    else:
        k = max(0.0, 1 - (t - m["t_rel"]) / CFG["RAMP"]) if CFG["RAMP"] else 0.0
    m["s_now"] = k * m["s"]
    if CFG["KN"]:
        m["vec"] = None
        if m["t_rel"] is None and m["closing"] == 0 and np.any(m["d"]):
            e = goal - eef[:2]
            c = knobs.features(knobs.predict(ctx, obs))            # the plan after the frame shift
            err = e - np.array([c["x"], c["y"]]) if eef[2] > m["pick"][2] + CFG["KZ"] else e
            m["vec"] = knobs.vector(m["K"], x=CFG["KN"] * err[0], y=CFG["KN"] * err[1])
    if CFG["KE"]:
        m["vec"] = None; tr = []
        if m["t_rel"] is None and m["closing"] == 0 and np.any(m["d"]) and eef[2] > CFG["ZF"]:
            v = torch.zeros(m["E"]["P"].shape[0])
            for _ in range(int(CFG["IT"])):                     # Newton steps on the VLA's own predicted next 10 steps
                c = knobs.features(knobs.predict(ctx, obs))
                g = goal + np.array([np.interp(eef[2] + c["z10"], [0.05, CFG["ZT"]], [CFG["DROP"], 0.0]), 0.0])   # the trained
                want = CFG["KE"] * (g - eef[:2])                 # reach slides 2 cm toward the robot while it closes in
                want = want * min(1.0, CFG["VMAX"] / max(1e-6, np.hypot(*want))); e = want - np.array([c["x10"], c["y10"]])
                tr.append((e * 100).round(1).tolist())
                v = v + knobs.vector(m["E"], x10=e[0], y10=e[1]); m["vec"] = v
        elif CFG["CARRY"] and m["t_rel"] is not None and t > m["t_rel"] + 5 and m["closing"] > 0:
            v = torch.zeros(m["E"]["P"].shape[0])                # carry: only the cross-track (x) error to the unmoved place
            gap = m["place"][:2] + [CFG["PX"] + .01 * min(m["stall"], 2), 0] - eef[:2]                       # and, close to the place, the overshoot in y
            for _ in range(int(CFG["IT"])):
                c = knobs.features(knobs.predict(ctx, obs))
                ex = np.clip(CFG["CARRY"] * gap[0], -.04, .04) - c["x10"]
                ey = CFG["CARRY"] * gap[1] - c["y10"] if abs(gap[1]) < .09 else 0.0
                # height of the trained carry (place + HZ) until above the place: the shorter carry otherwise stays 6 cm too low
                ez = np.clip(m["place"][2] + CFG["HZ"] - eef[2], -.02, .07) - c["z10"] if CFG["HZ"] and abs(gap[1]) > .05 else 0.0
                ez = max(ez, 0.0) if _ == 0 else ez * (tr[0][2] > 0)
                tr.append([round(x * 100, 1) for x in (ex, ey, ez)])
                v = v + knobs.vector(m["C"], x10=ex, y10=ey, z10=ez); m["vec"] = v
            if m["stall"] >= 3:                                  # resting on the place for 3 chunks: open with the gripper knob
                m["vec"] = v + knobs.vector(m["C"], grip=-1.5)
        if m["vec"] is not None and CFG["CTRL"]:               # controls: same size, wrong direction / no self-prediction
            if CFG["CTRL"] == "rand":
                g = torch.Generator().manual_seed(0); r = torch.randn(m["vec"].shape, generator=g)
                m["vec"] = r / r.norm() * m["vec"].norm()
            elif CFG["CTRL"] == "neg":
                m["vec"] = -m["vec"]
        ctx.log("newton", tr); ctx.log("norm", 0.0 if m["vec"] is None else float(m["vec"].norm()))
    ctx.log("c", {"eef": (eef * 100).round(1).tolist(), "err": ((goal - eef[:2]) * 100).round(1).tolist(), "s": (m["s_now"] * 100).round(1).tolist()})
    return []


def on_step(t, obs, action, ctx):
    m = ctx.memory
    q, z = float(obs["robot0_gripper_qpos"][0]), float(obs["robot0_eef_pos"][2])
    m["closing"] = m["closing"] + 1 if action[6] > 0 else 0
    if m["closing"] >= 8 and 0.002 < q < 0.0393:          # closed on something (empty fingers reach 0 by then)
        m["zmin"] = min(m["zmin"], z)
        if m["t_rel"] is None and z > m["zmin"] + CFG["LIFT"]:
            m["t_rel"] = t; ctx.log("held", {"t": t, "q": q, "eef": np.round(obs["robot0_eef_pos"], 3).tolist()})
    elif m["t_rel"] is None:
        m["zmin"] = 9.
    if m["t_rel"] is not None and t - m["t_rel"] < 80 and q < 0.002:
        m["t_rel"] = None                                     # dropped: re-aim again
    return None
