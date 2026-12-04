"""E93: does the object noun change the VLA's first reach in a libero_object layout? Predicted 50-step endpoint (cm) of the first
chunks of frozen episodes under 'pick up the <obj> and place it in the basket' for the 10 libero_object objects."""
import sys
sys.path[:0] = [".", "library"]
import numpy as np
from steerlib import analysis
from steer.lab import Lab
pol, lab, _ = analysis.load()
OBJ = ["alphabet soup", "cream cheese", "salad dressing", "bbq sauce", "ketchup", "tomato sauce", "butter", "milk",
       "chocolate pudding", "orange juice"]
for f in sys.argv[1:]:
    ep = Lab.load(f)
    print(f, ep.instruction)
    for i in [0, 2]:
        obs = ep.obs(i)
        rows = []
        for o in OBJ:
            a = lab.chunk(obs, f"pick up the {o} and place it in the basket", seed=0)
            end = np.clip(a[:, :3], -1, 1).sum(0) * 0.95
            rows.append(end)
        R = np.array(rows)
        print(f"  chunk {i}: eef {np.round(obs['robot0_eef_pos'], 3)} spread of endpoints (cm) {np.round(R.std(0), 1)}")
        for o, r in zip(OBJ, R):
            print(f"    {o:18s} {np.round(r, 1)}")
