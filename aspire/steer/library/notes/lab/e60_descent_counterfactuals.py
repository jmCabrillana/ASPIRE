"""E60: what gates the DESCENT (the real placing bottleneck, E54)? Near-goal holding chunks of kb episodes (E47 rows), with the
episode's lever (P8 @ tracked delta) applied, planned descent = z of the 50-step endpoint (and of the first 10 steps). Counterfactual
inputs: (a) state eef shifted by -delta (virtual frame: the hand appears at the memorised place point), (b) both images replaced by
the trained layout's last holding chunk (pre-place) of the same task (rec10), (c) both, (d) lever OFF with (a) (the VLA's own plan
in the virtual frame). Successes vs failures of kb separately."""
import sys, json, glob
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A, knobs

policy, lab, _ = A.load()
K = knobs.load("transport", 0)
rows = json.load(open("outputs/s3/e47.json"))
pre = {}
for t in set(r["task"] for r in rows):
    for f in sorted(glob.glob(f"outputs/programs/rec10/libero_spatial__{t}/episode_*.npz")):
        ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]
        h = [i for i in range(len(ep)) if 0.0005 < q[i] < 0.03]
        if ep.success and h:
            pre[t] = ep.obs(h[-1]); break
res = {}
for r in rows[::2]:
    if r["task"] not in pre:
        continue
    f = f"outputs/programs/dest_swap_kb/libero_spatial_swap__{r['task']}/episode_{r['ep']}.npz"
    tr = json.load(open(f.replace(".npz", ".json")))
    pl = np.array([x for x in tr["trace"]["log"] if x["key"] == "place"][0]["value"]["delta_cm"]) / 100
    ep = lab.load(f); i = list(ep.data["t"]).index(r["t"]); o = ep.obs(i)
    v = knobs.vector(K, x=pl[0], y=pl[1]).cuda()
    vf = dict(o); vf["robot0_eef_pos"] = o["robot0_eef_pos"] - np.r_[pl, 0.0]
    im = dict(o); im["agentview_image"] = pre[r["task"]]["agentview_image"]; im["robot0_eye_in_hand_image"] = pre[r["task"]]["robot0_eye_in_hand_image"]
    both = dict(vf); both["agentview_image"] = im["agentview_image"]; both["robot0_eye_in_hand_image"] = im["robot0_eye_in_hand_image"]
    for name, ob, lever in (("as is (lever)", o, True), ("virtual-frame state (lever)", vf, True), ("trained images (lever)", im, True),
                            ("both (lever)", both, True), ("virtual-frame state, lever OFF", vf, False)):
        if lever:
            with lab.edit("expert", 0, lambda x: x + v.to(x.dtype)):
                c = lab.chunk(ob, ep.instruction)
        else:
            c = lab.chunk(ob, ep.instruction)
        F = knobs.features(c)
        res.setdefault((r["success"], name), []).append((F["z10"] * 100, F["z"] * 100))
for (succ, name), v in sorted(res.items(), key=lambda x: (not x[0][0], x[0][1])):
    v = np.array(v)
    print(f"{'SUCCESS' if succ else 'FAILURE'} eps | {name:32s} n={len(v)}: planned z in 10 steps {np.median(v[:, 0]):+.1f} cm, "
          f"over 50 steps {np.median(v[:, 1]):+.1f} cm", flush=True)
