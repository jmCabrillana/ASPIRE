"""E47: RECEDING-HORIZON PROCRASTINATION as the cause of the hover. On the saved dest_swap_kb episodes (spatial_swap 0/2/4/5/7/9,
eps 0-4, chunk every 10 steps), for every chunk where the robot holds the bowl, low (z < reference place + 8 cm) and within
12 cm of the tracked goal: the VLA's predicted chunk WITH the episode's lever (v = P @ tracked delta, as kb applied before
feedback), fixed seed:
  release_at (first step with gripper < 0), displacement in the executed first 10 steps vs the whole 50-step chunk.
Compared with the trained pre-release observations (E43: release_at median 8)."""
import sys, glob, json, re
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A

policy, lab, _ = A.load()
P = torch.load("library/directions/knobs_transport_L0.pt")["P"].cuda()


def rel(c):
    o = np.where(c[:, 6] < 0)[0]
    return int(o[0]) if len(o) else 50


rows = []
for f in sorted(glob.glob("outputs/programs/dest_swap_kb/libero_spatial_swap__*/episode_*.npz")):
    t = int(re.search(r"swap__(\d+)", f).group(1)); e = int(re.search(r"episode_(\d+)", f).group(1))
    tr = json.load(open(f.replace(".npz", ".json")))
    pl = [x for x in tr["trace"]["log"] if x["key"] == "place"][0]["value"]["delta_cm"]
    ref = np.load(f"library/references/libero_spatial__{t}.npz")
    goal = ref["place"][:2] + np.array(pl) / 100
    ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]; X = ep.data["robot0_eef_pos"]
    v = P @ torch.tensor([pl[0] / 100, pl[1] / 100, 0, 0, 0, 0, 0, 0], device="cuda", dtype=torch.float32)
    for i in range(len(ep)):
        if not (0.0005 < q[i] < 0.03) or X[i, 2] > ref["place"][2] + 0.08 or np.linalg.norm(X[i, :2] - goal) > 0.12:
            continue
        with lab.edit("expert", 0, lambda o: o + v.to(o.dtype)):
            c = lab.chunk(ep.obs(i), ep.instruction)
        p = A.path(c)
        exec_next = (X[i + 1] - X[i]) if i + 1 < len(ep) else np.full(3, np.nan)
        rows.append(dict(task=t, ep=e, success=ep.success, t=int(ep.data["t"][i]), err=float(np.linalg.norm(X[i, :2] - goal)),
                         release_at=rel(c), d10=float(np.linalg.norm(p[9, :2])), d50=float(np.linalg.norm(p[49, :2])),
                         z10=float(p[9, 2]), z50=float(p[49, 2]), exec=float(np.linalg.norm(exec_next[:2]))))
json.dump(rows, open("outputs/s3/e47.json", "w"), indent=1)
import collections
for succ in (True, False):
    R = [r for r in rows if r["success"] == succ]
    ra = np.array([r["release_at"] for r in R])
    print(f"{'SUCCESS' if succ else 'FAILURE'} episodes: {len(R)} near-goal holding chunks; release_at median {np.median(ra):.0f}, "
          f"P(<10) {(ra < 10).mean():.2f}, P(10..49) {((ra >= 10) & (ra < 50)).mean():.2f}, P(none) {(ra == 50).mean():.2f}; "
          f"planned xy move 10 steps {np.median([r['d10'] for r in R]) * 100:.1f} cm vs 50 steps {np.median([r['d50'] for r in R]) * 100:.1f} cm; "
          f"planned z 10 / 50 steps {np.median([r['z10'] for r in R]) * 100:.1f} / {np.median([r['z50'] for r in R]) * 100:.1f} cm; "
          f"error to goal median {np.median([r['err'] for r in R]) * 100:.1f} cm", flush=True)
by = collections.defaultdict(list)
for r in rows:
    by[(r["task"], r["ep"], r["success"])].append(r["release_at"])
for k, v in sorted(by.items()):
    print(k, v)
