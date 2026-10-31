"""E87: is the place memory language-free once the bowl is held? Holding chunks (+2..+6 after the grasp) of frozen10 swap-8
recordings; predicted 50-step endpoint shift (adapter on - off) of the swap-2 place memory (kbdistil_swap2_expert) under: the
episode's instruction (task 8), the adapter's own training instruction (task 2), another spatial instruction (task 5), a goal-suite
instruction ('put the bowl on the plate') and an empty instruction. Same for REACH chunks (before the grasp)."""
import sys, glob, json
sys.path[:0] = ['library', '.']
import numpy as np
from steer import lora
from steerlib import analysis as A
policy, lab, _ = A.load()
tr = json.load(open("library/notes/lab/trained_instructions.json"))
INS = {"own (task 8)": None, "adapter's (task 2)": tr["libero_spatial"][2], "other (task 5)": tr["libero_spatial"][5],
       "goal 'put the bowl on the plate'": "put the bowl on the plate", "empty": ""}
hold, reach = [], []
for f in sorted(glob.glob("outputs/programs/frozen10/libero_spatial_swap__8/episode_*.npz"))[:6]:
    ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]; h = np.nonzero((q > 0.0015) & (q < 0.03))[0]
    if len(h) == 0: continue
    hold += [(ep, i) for i in range(h[0] + 2, min(h[0] + 7, len(ep)))]
    reach += [(ep, i) for i in range(1, h[0] - 1)]
meta = json.load(open("library/adapters/kbdistil_swap2_expert.json"))
def ends(items, ins):
    return np.array([A.path(lab.chunk(ep.obs(i), ep.instruction if ins is None else ins))[-1][:2] for ep, i in items])
for name, items in (("HOLDING", hold), ("REACH", reach)):
    for k, ins in INS.items():
        off = ends(items, ins)
        ad = lora.attach(policy, targets=tuple(meta["targets"]), where=meta["where"], rank=meta["rank"]); lora.load(ad, "library/adapters/kbdistil_swap2_expert.pt")
        on = ends(items, ins); lora.detach(policy, ad)
        d = on - off
        print(f"{name} ({len(items)} obs) instr {k:34s}: adapter shift mean {np.round(d.mean(0)*100,1)} cm, |shift| {np.linalg.norm(d,axis=1).mean()*100:.1f} cm", flush=True)
