"""E44: release levers compared on holding observations where the VLA would NOT release (transport chunks of trained spatial
successes, and pre-release observations whose images come from the transport, E43's strongest blocker):
 - closed-form gripper knob (E42: column 'grip' of pinv(J_mean) at expert L0/L4, from transport or prerelease Jacobians), dose d
   = requested change of the mean gripper action over the first 10 steps (-1 = halfway to open);
 - the single gripper-switch neuron expert L4 #1855 (E28) with Neurons doses.
Metrics: release_at (first step with gripper < 0), P(release within 10 steps), endpoint change (cm, the motion side effect)."""
import sys, glob, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A
from steer.hooks import layers

policy, lab, N = A.load()


def release_at(c):
    o = np.where(c[:, 6] < 0)[0]
    return int(o[0]) if len(o) else 50


sets = {"transport": [], "pre_img_transport": []}
for f in sorted(glob.glob("outputs/programs/rec10/libero_spatial__*/episode_*.npz")):
    ep = lab.load(f)
    if not ep.success:
        continue
    q = ep.data["robot0_gripper_qpos"][:, 0]
    hold = [i for i in range(len(ep)) if 0.0005 < q[i] < 0.03]
    if len(hold) < 3:
        continue
    sets["transport"].append((ep.obs(hold[1]), ep.instruction))
    o = ep.obs(hold[-1]); e = ep.obs(hold[1])
    o["agentview_image"], o["robot0_eye_in_hand_image"] = e["agentview_image"], e["robot0_eye_in_hand_image"]
    sets["pre_img_transport"].append((o, ep.instruction))


def knob(L, phase, d):
    f = torch.load(f"library/directions/knobs_{phase}_L{L}.pt")
    v = (f["P"][:, 6] * d).cuda()
    return lab.edit("expert", L, lambda o: o + v.to(o.dtype))


import contextlib
levers = {"none": lambda: contextlib.nullcontext()}
for L in (0, 4):
    for ph in ("transport", "prerelease"):
        for d in (-0.5, -1.0, -1.5, -2.0):
            levers[f"knob_{ph}_L{L}_d{d}"] = (lambda L=L, ph=ph, d=d: knob(L, ph, d))
ACT = None
for d in (-1, -2, -3):
    levers[f"neuron1855_d{d}"] = (lambda d=d: N.push([("expert", 4, 1855, d * 81.04)]))
res = {}
for sname, items in sets.items():
    base = [lab.chunk(o, i) for o, i in items]
    for name, mk in levers.items():
        ra, dend = [], []
        for (o, i), b in zip(items, base):
            with mk():
                c = lab.chunk(o, i)
            ra.append(release_at(c)); dend.append(np.linalg.norm(A.path(c)[-1] - A.path(b)[-1]) * 100)
        ra = np.array(ra)
        res[f"{sname}|{name}"] = [float(np.median(ra)), float((ra < 10).mean()), float(np.median(dend))]
        print(f"{sname:18s} {name:30s} release_at med {np.median(ra):5.1f} P(<10) {(ra < 10).mean():.2f}  endpoint change med "
              f"{np.median(dend):5.1f} cm", flush=True)
json.dump(res, open("outputs/s3/e44.json", "w"), indent=1)
