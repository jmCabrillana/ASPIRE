"""E58: where does the memorised destination enter the motion code? Same holding observation (goal scene, bowl in hand, from frozen
'put the bowl on the stove' / 'put the bowl on the plate' / 'put the bowl on top of the cabinet' recordings), instruction A vs B
(different destinations). Patch ONLY the expert-L0 MLP output of run B into run A (all action tokens, every flow step):
fraction of the endpoint change A -> B reproduced. Then patch only its projection onto the 8-knob subspace (P Jm delta) and onto
its orthogonal complement. Also the same for expert L4 and L8 (does the destination keep being written in later layers?)."""
import sys, glob
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A, knobs

policy, lab, _ = A.load()
INS = ["put the bowl on the stove", "put the bowl on the plate", "put the bowl on top of the cabinet"]
obs = []
for t in (1, 8, 4):
    for f in sorted(glob.glob(f"outputs/programs/none/libero_goal__{t}/episode_*.npz"))[:3]:
        ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]
        obs += [ep.obs(i) for i in range(len(ep)) if 0.0005 < q[i] < 0.03][:1]
print(len(obs), "holding obs", flush=True)


def end(o, ins, edit=None, L=0):
    if edit is None:
        return A.path(lab.chunk(o, ins))[-1, :2]
    with lab.edit("expert", L, edit):
        return A.path(lab.chunk(o, ins))[-1, :2]


for L in (0, 4, 8):
    K = knobs.load("transport", L)
    Pm = (K["P"] @ K["Jm"]).cuda()                     # projector onto the knob directions (oblique, rank 8)
    res = {"full": [], "knob": [], "rest": []}
    for o in obs:
        for a in range(3):
            for b in range(3):
                if a == b:
                    continue
                eA, eB = end(o, INS[a]), end(o, INS[b])
                if np.linalg.norm(eB - eA) < 0.03:
                    continue
                capB = lab.capture(o, INS[b], "expert", [L])[L].cuda()     # (steps, 50, 720)
                capA = lab.capture(o, INS[a], "expert", [L])[L].cuda()
                D = capB - capA
                for name, Dx in (("full", D), ("knob", D @ Pm.T), ("rest", D - D @ Pm.T)):
                    st = {"i": 0}

                    def fn(out, Dx=Dx, st=st):
                        d = Dx[min(st["i"], len(Dx) - 1)]; st["i"] += 1
                        return out + d.to(out.dtype)[None]
                    e = end(o, INS[a], fn, L)
                    s = eB - eA
                    res[name].append(float((e - eA) @ s / (s @ s)))
    print(f"expert L{L}: fraction of the destination change reproduced by patching the L{L} MLP output: full "
          f"{np.median(res['full']):.2f}, knob-subspace part {np.median(res['knob']):.2f}, rest {np.median(res['rest']):.2f} "
          f"(n={len(res['full'])} pairs)", flush=True)
