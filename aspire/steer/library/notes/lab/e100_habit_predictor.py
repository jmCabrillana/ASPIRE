"""E100: zero-episode predictor of a candidate plan's success. For each adapted task (outputs/adapt/<tag>/<task>/: screen0 run
saved the first episode's observations; log.txt has the candidates' tallies), compute on the first chunk(s) of episode 0:
  habit  = endpoint distance (cm) between the candidate's first chunk and the EMPTY instruction's (the scene habit)
  vs_new = distance between the candidate's and the new instruction's first chunk
and relate them to the candidate's measured success rate (all rounds)."""
import glob
import json
import re
import sys
sys.path[:0] = [".", "library"]
import numpy as np
from scipy.stats import spearmanr
from steerlib import analysis
from steer.lab import Lab

pol, lab, _ = analysis.load()
rows = []
for logf in sorted(glob.glob("outputs/adapt/s5_v*/*/log.txt")):
    d = logf.rsplit("/", 1)[0]
    f0 = glob.glob(d + "/run01/episode_0.npz")
    m = [l for l in open(logf) if "tally " in l]
    if not f0 or not m:
        continue
    tally = json.loads(m[-1].split("tally ", 1)[1])
    ep = Lab.load(f0[0])
    obs = [ep.obs(i) for i in range(min(3, len(ep)))]
    new = ep.instruction
    end = lambda s: np.mean([np.clip(lab.chunk(o, s, seed=0)[:, :3], -1, 1).sum(0) * 0.95 for o in obs], 0)
    e_empty, e_new = end(""), end(new)
    for k, (s, n) in tally.items():
        try:
            plan, ad = json.loads(k)
        except json.JSONDecodeError:
            plan, ad = k.split(" || "), None
        if ad or n < 2:
            continue
        first = plan[0] if isinstance(plan[0], str) else plan[0]["instr"]
        e = end(first)
        rows.append((d.split("/")[-1], first[:60], s, n, s / n, float(np.linalg.norm(e - e_empty)), float(np.linalg.norm(e - e_new))))
for r in rows:
    print(f"{r[0]:22s} {r[2]}/{r[3]} habit {r[5]:5.1f} vs_new {r[6]:5.1f}  {r[1]}")
R = np.array([r[4:] for r in rows])
print("n", len(rows), "spearman(rate, habit)", spearmanr(R[:, 0], R[:, 1]), "spearman(rate, vs_new)", spearmanr(R[:, 0], R[:, 2]))
