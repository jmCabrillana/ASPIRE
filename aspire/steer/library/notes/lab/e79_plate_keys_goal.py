"""E79: false-positive check of the place-memory keys (spatial scenes) on goal-suite scenes (libero_goal, goal_swap, goal_lan):
plate scores at the T/A/B pixels; any non-T score >= 0.65 would attach a spatial adapter in a goal scene."""
import glob, sys
sys.path[:0] = ["library", "."]
import numpy as np
from steerlib import scene, analysis
pol, lab, neu = analysis.load(); vla = pol.policy
keys = np.load("library/adapters/place_keys.npy", allow_pickle=True).item()
for d in sorted(glob.glob("outputs/programs/*/libero_goal*__*")):
    fs = sorted(glob.glob(d + "/episode_*.npz"))[:2]
    for f in fs:
        im = np.load(f)["agentview_image"][0]; F = scene.patch_features(vla, im)
        sc = {k: round(float(F[scene.disc_mask(m["px"], 1)].mean(0) @ m["key"] / np.linalg.norm(F[scene.disc_mask(m["px"], 1)].mean(0))), 2) for k, m in keys.items()}
        flag = "FALSE+" if max(sc["A"], sc["B"]) >= 0.65 and max(sc, key=sc.get) != "T" else ""
        print(d.split("/")[-1], d.split("/")[2], sc, flag)
