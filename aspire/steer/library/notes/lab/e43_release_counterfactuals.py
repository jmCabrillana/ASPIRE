"""E43: WHAT DECIDES THE RELEASE? Cheapest discriminating experiment for the release bottleneck (every swap program hovers
1-4 cm from the target without letting go). On the frozen VLA's own pre-release observations (last holding chunk of trained
spatial successes, chunk every 10 steps), counterfactual inputs, one at a time, and the predicted chunk's release:
 release_at = first step whose gripper action is < 0 (opens), 50 if none; p10 = fraction with release_at < 10 (the executed part).
Counterfactuals: state eef shifted in x/y (2, 4, 8 cm) or z (+3, +6 cm); wrist / agentview image translated (8, 16, 32 px);
wrist / agentview / state / all taken from an earlier transport chunk of the same episode (not over the target yet).
If small state shifts kill the release -> the release is gated by the memorised position (proprio); if wrist shifts kill it ->
visual alignment; if neither -> it is the gestalt of both images.
Also run with --obs <npz glob> to score any saved hover observations (holding, hand near the target, no release)."""
import sys, glob, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A

policy, lab, _ = A.load()


def release_at(chunk):
    o = np.where(chunk[:, 6] < 0)[0]
    return int(o[0]) if len(o) else 50


def shift_img(img, du, dv):
    out = np.roll(img, (dv, du), axis=(0, 1))
    if dv > 0: out[:dv] = img[:1]
    if dv < 0: out[dv:] = img[-1:]
    if du > 0: out[:, :du] = img[:, :1]
    if du < 0: out[:, du:] = img[:, -1:]
    return out


items = []
for f in sorted(glob.glob("outputs/programs/rec10/libero_spatial__*/episode_*.npz")):
    ep = lab.load(f)
    if not ep.success:
        continue
    q = ep.data["robot0_gripper_qpos"][:, 0]
    hold = [i for i in range(len(ep)) if 0.0005 < q[i] < 0.03]
    if len(hold) < 3:
        continue
    items.append((ep, hold[-1], hold[1]))
print(len(items), "pre-release observations", flush=True)

conds = {"base": lambda o, e: o}
for d in (0.02, 0.04, 0.08):
    for ax, sgn in ((0, 1), (0, -1), (1, 1), (1, -1)):
        def f(o, e, d=d, ax=ax, sgn=sgn):
            o = dict(o); p = o["robot0_eef_pos"].copy(); p[ax] += sgn * d; o["robot0_eef_pos"] = p; return o
        conds[f"state_{'xy'[ax]}{'+' if sgn > 0 else '-'}{int(d * 100)}cm"] = f
for d in (0.03, 0.06):
    def f(o, e, d=d):
        o = dict(o); p = o["robot0_eef_pos"].copy(); p[2] += d; o["robot0_eef_pos"] = p; return o
    conds[f"state_z+{int(d * 100)}cm"] = f
for key, nm in (("robot0_eye_in_hand_image", "wrist"), ("agentview_image", "agent")):
    for px in (8, 16, 32):
        for du, dv in ((px, 0), (-px, 0), (0, px), (0, -px)):
            def f(o, e, key=key, du=du, dv=dv):
                o = dict(o); o[key] = shift_img(o[key], du, dv); return o
            conds[f"{nm}_shift{px}px_{du:+d}_{dv:+d}"] = f
for nm, keys in (("wrist_from_transport", ["robot0_eye_in_hand_image"]), ("agent_from_transport", ["agentview_image"]),
                 ("images_from_transport", ["robot0_eye_in_hand_image", "agentview_image"]),
                 ("state_from_transport", ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]),
                 ("eefpos_from_transport", ["robot0_eef_pos"])):
    def f(o, e, keys=keys):
        o = dict(o)
        for k in keys:
            o[k] = e[k]
        return o
    conds[nm] = f

res = {}
for name, fn in conds.items():
    ra = []
    for ep, i, j in items:
        o, e = ep.obs(i), ep.obs(j)
        ra.append(release_at(lab.chunk(fn(o, e), ep.instruction)))
    ra = np.array(ra)
    res[name] = {"median": float(np.median(ra)), "p10": float((ra < 10).mean()), "p50": float((ra < 50).mean())}
    print(f"{name:32s} release_at median {np.median(ra):5.1f}  P(<10) {res[name]['p10']:.2f}  P(any) {res[name]['p50']:.2f}",
          flush=True)
json.dump(res, open("outputs/s3/e43_release.json", "w"), indent=1)
