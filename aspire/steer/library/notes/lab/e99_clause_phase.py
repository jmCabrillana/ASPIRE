"""E99: per chunk of a successful superset episode, endpoint distance (cm, fixed seed) between the chunk predicted under the
trained composite wording and under other wordings (the sub-goal clause, ...). Shows in which phase the new wording already
'means' the same as the composite."""
import sys
sys.path[:0] = [".", "library"]
import numpy as np
from steerlib import analysis
from steer.lab import Lab
pol, lab, _ = analysis.load()
f, comp, *others = sys.argv[1:]
ep = Lab.load(f)
end = lambda o, s: np.clip(lab.chunk(o, s, seed=0)[:, :3], -1, 1).sum(0) * 0.95
print(f, "success", ep.success, len(ep), "chunks")
for i in range(0, len(ep), 2):
    o = ep.obs(i); r = end(o, comp)
    q = o["robot0_gripper_qpos"][0]
    print(f"  chunk {i:2d} t {int(ep.data['t'][i]):3d} eef {np.round(o['robot0_eef_pos'], 2)} grip {q:.3f} | " +
          " ".join(f"{np.linalg.norm(end(o, s) - r):5.1f}" for s in others))
