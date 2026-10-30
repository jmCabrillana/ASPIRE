"""E42b: do the E42 knobs (pinv of the mean feature Jacobian, computed on trained SPATIAL scenes) transfer to other scenes and
tasks: libero_goal (drawers, stove, wine bottle, cream cheese) observations, reach and holding? Same knob test as E42."""
import sys, glob
sys.path[:0] = ['library', '.']
import numpy as np, torch
sys.argv = [sys.argv[0], "0"]
exec(open("library/notes/lab/e42_action_knobs.py").read().split("TRAIN_T, TEST_T")[0])   # helpers + model


def goal_obs():
    out = {"reach": [], "hold": []}
    for f in sorted(glob.glob("outputs/programs/none/libero_goal__*/episode_*.npz")):
        ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]
        for i in range(1, len(ep)):
            out["hold" if 0.0005 < q[i] < 0.03 else "reach"].append((ep.obs(i), ep.instruction, 0))
    return out


STEP = torch.tensor([0.08, 0.08, 0.05, 0.3, 0.3, 0.3, 1.0, 0.3], device=dev)
G = goal_obs()
for phase, kn in (("reach", "reach"), ("hold", "transport")):
    data = G[phase][:32]
    for L in (0, 4):
        P = torch.load(f"library/directions/knobs_{kn}_L{L}.pt")["P"].to(dev)
        M = np.zeros((8, 8))
        for k in range(8):
            d = torch.zeros(8, device=dev); d[k] = STEP[k]; res = []
            for i in range(0, len(data), 16):
                batch = bb(data[i:i + 16])
                res.append(feats(run(batch, L, P @ d)) - feats(run(batch, L, torch.zeros(P.shape[0], device=dev))))
            M[k] = (torch.cat(res).mean(0) / STEP).cpu().numpy()
        print(f"\nlibero_goal {phase} ({len(data)} obs), knobs_{kn}_L{L}: diag {np.round(np.diag(M), 2)}  max |off-diag| "
              f"{np.abs(M - np.diag(np.diag(M))).max():.2f}", flush=True)
