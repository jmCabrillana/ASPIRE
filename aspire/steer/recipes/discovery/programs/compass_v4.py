"""Sentence compass (steerlib/compass.py): the frozen VLA's own plans for 8 trained-place sentences, mixed into the flow, close a loop on
(a) the cheese seen by the wrist camera until the grasp, (b) the pose where the VLA's own trained runs lay the bottle on the rack.
Env: SIGN=-1 opposite; SHUF=1 same weights on the wrong sentences; SET=places|odd|directions; PICK=0 / CARRY=0 switch a phase off."""
import os, numpy as np
from scipy.spatial.transform import Rotation as Ro
from steerlib import compass, bluebox_wrist as bluebox
from steerlib.wristloc import yaw
DESCRIPTION = "sentence compass"
N_ACTION_STEPS = 10
G = lambda k, d: os.environ.get(k, d)
SETS = {"places": compass.PLACES,
        "directions": ["move left", "move right", "move forward", "move backward", "move up", "move down", "turn the wrist", "stay still"],
        "odd": ["Once upon a time", "1 2 3 4 5", "quantum physics", "the president of France", "lorem ipsum dolor", "banana", "def f(x): return x", "a photo of a kitchen"]}
CLOCK = int(G("CLOCK", "35"))                                                    # plan-clock shift that lets go (0 = off)
PICK, CARRY = int(G("PICK", "1")), int(G("CARRY", "1"))
RACK = np.array([float(x) for x in G("RACK", "-20.5,-20,118").split(",")])      # goal 9: the bottle (6 cm along +y from the hand) comes to rest around (-18,-20); the cheese centre is 2.5 cm along +x of the hand
SEARCH = [(0, 0), (2, 0), (0, 3), (-2, 0), (0, -3)]                              # small search on the rack while pressing, cm
ROT = np.array([.122, .094, .108])                                              # rad per summed rotation unit (own rollouts)


def setup(ctx):
    st = ctx.memory; sh = [3, 5, 0, 6, 7, 1, 4, 2] if G("SHUF", "0") == "1" else None
    st["C"] = compass.Compass(ctx, SETS[G("SET", "places")], sign=float(G("SIGN", "1")), shuffle=sh)
    st.update(phase="reach", est=[], closed=0, low=0, tries=0, way=0, n3=0)


def program(t, obs, internals, ctx):
    st = ctx.memory; C = st["C"]; C.seed = t; C.w = None; C.clock = 0
    p = np.asarray(obs["robot0_eef_pos"]) * 100; q = Ro.from_quat(obs["robot0_eef_quat"]); w = 200 * float(obs["robot0_gripper_qpos"][0])
    if "R0" not in st: st["R0"], st["y0"] = q, yaw(obs["robot0_eef_quat"])
    rot = np.clip((st["R0"] * q.inv()).as_rotvec() / ROT, -2.5, 2.5); ph = st["phase"]
    if ph == "carry" and w < 0.5 and st["way"] < 3: ph = st["phase"] = "reach"; st.update(est=[], closed=0, way=0); st["tries"] += 1; ctx.log("empty", t)
    want, wt = {}, {}
    if ph in ("reach", "close"):
        r = bluebox.locate(obs, st["y0"])
        if r is not None and not r["cut"] and p[2] > 95: st["est"].append(r["xy"] * 100)
        g = np.median(st["est"][-4:], 0) if st["est"] else None; ctx.log("est", None if g is None else np.round(g, 1).tolist())
        if not PICK or g is None: return []
        e = g + np.array([float(G("GX", "1")) if p[2] > 94 else 0, 0]) - p[:2]; d = np.linalg.norm(e)
        if ph == "close" and p[2] > 94.5 and w > 5.5: ph = st["phase"] = "reach"             # closed on air: open again and go on
        if ph == "close": want = dict(x=0, y=0, z=0, grip=.95)
        else:
            s = e * min(1, 4.5 / max(d, 1e-6)); zt = 90.8 if d < 2.0 or (d < 4 and p[2] < 94) else 98.0
            want = dict(x=s[0], y=s[1], z=np.clip((zt - p[2]) / 1.2, -5, 3))
            if p[2] > 92.5: want['grip'] = -1.0; wt['grip'] = 10.0                   # do not close on schedule, wait until low
        rot[:2] *= .7
    else:
        if not CARRY: return []
        X, Y, Z = RACK; way = st["way"]
        if way == 0 and p[2] > 112 and p[0] < -14: way = 1
        if way == 1 and p[1] < 0 and p[2] > 117: way = 2
        if way == 2 and np.linalg.norm(p[:2] - RACK[:2]) < 2.5: way = 3
        st["way"] = way; T = [np.r_[X if p[2] > 97 else p[0], max(p[1], 9), 121], np.array([X, -6, 122]), np.array([X, Y, Z + 4]), np.array([X, Y, Z - 12]) + np.r_[SEARCH[(st['n3'] // 3) % len(SEARCH)], 0]][way]
        st['n3'] = st['n3'] + 1 if way == 3 else 0
        if way == 3 and CLOCK and st['n3'] >= 3 and p[2] < 120:               # resting on the rack: read the plan's later part, where the VLA lets go
            C.clock = CLOCK; ctx.log('clock', f"{t} {np.round(p, 1).tolist()} w{w:.1f}"); return []
        e = T - p; s = e[:2] * min(1, 6 / max(np.linalg.norm(e[:2]), 1e-6)); want = dict(x=s[0], y=s[1], z=np.clip(e[2] / 1.2, -2.5, 5), grip=.95)
    want.update(rx=rot[0], ry=rot[1], rz=rot[2])
    i = C.command(obs, want, wt, wmax=14.0); f = lambda a: " ".join("%.1f" % v for v in a)
    ctx.log("cmd", f"{t} {ph}{st['way']} p {f(p)} yaw {np.degrees(yaw(obs['robot0_eef_quat']) - st['y0']):.0f} w{w:.1f} want {f(i['want'])} | nat {f(i['nat'])} | got {f(i['got'])} | mix {f(i['w'])}")
    return []


def on_step(t, obs, action, ctx):
    st = ctx.memory; w = 200 * float(obs["robot0_gripper_qpos"][0])
    if st["phase"] in ("reach", "close"):
        if action[6] > 0: st["closed"] += 1
        else: st["closed"] = 0
        low = 100 * float(obs["robot0_eef_pos"][2]) < 93.2
        if st["closed"] >= 1 and st["phase"] == "reach" and w < 7.9 and low: st["phase"] = "close"
        if st["closed"] == 0: st["phase"] = "reach"
        if st["closed"] >= 12 and st["phase"] == "close": st["phase"] = "carry"; st["way"] = 0; ctx.log("hold", f"{t} w{w:.1f} {np.round(np.asarray(obs['robot0_eef_pos']) * 100, 1).tolist()}")
    elif action[6] < 0 and w > 6.5 and st["way"] < 3: st["phase"] = "reach"; st.update(closed=0, est=[], way=0); ctx.log("open", t)
