"""E49: knobs on the EXECUTED part of the chunk. Features: displacement over the first 10 steps (x10, y10, z10), rotation over
the first 10 steps (rx, ry, rz), mean gripper of the first 10 steps. P = pinv(J_mean) at expert L0 from trained spatial
transport chunks (tasks 0-4,6,8). Test: gain on tasks 5,7,9 and on the swap hover chunks (E47), for 10-step commands of 1, 2, 3 cm
(the robot moves ~0.0095 m per action unit per step: 3 cm in 10 steps is ~1/3 of full speed)."""
import sys, glob, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
sys.argv = [sys.argv[0], "0"]
exec(open("library/notes/lab/e42_action_knobs.py").read().split("TRAIN_T, TEST_T")[0])
NAMES7 = ["x10", "y10", "z10", "rx", "ry", "rz", "grip"]


def feats7(nc):
    a = nc * STD + MEAN
    d10 = a[:, :10, :3].clamp(-1, 1).sum(1) * 0.0095
    rot = a[:, :10, 3:6].sum(1)
    grip = a[:, :10, 6].mean(1, keepdim=True)
    return torch.cat([d10, rot, grip], 1)


TR = phase_obs([0, 1, 2, 3, 4, 6, 8], "transport", 3) + phase_obs([0, 1, 2, 3, 4, 6, 8], "prerelease", 2)
TE = phase_obs([5, 7, 9], "transport", 3) + phase_obs([5, 7, 9], "prerelease", 2)
rows = json.load(open("outputs/s3/e47.json"))
SW = []
for r in rows[::2]:
    f = f"outputs/programs/dest_swap_kb/libero_spatial_swap__{r['task']}/episode_{r['ep']}.npz"
    ep = lab.load(f); i = list(ep.data["t"]).index(r["t"])
    SW.append((ep.obs(i), ep.instruction, r["task"]))
print(len(TR), len(TE), len(SW), flush=True)
results = {}
for phase_name, reach in (("transport", False), ("reach", True)):
    if reach:
        TR = phase_obs([0, 1, 2, 3, 4, 6, 8], "reach", 3); TE = phase_obs([5, 7, 9], "reach", 3); SW = []
    W = layers(p, "expert")[0].mlp.down_proj.out_features
    Js = []
    for i in range(0, len(TR), 16):
        items = TR[i:i + 16]; batch = bb(items)
        v = torch.zeros(len(items), W, device=dev, requires_grad=True)
        f = feats7(run(batch, 0, v, grad=True))
        Js.append(torch.stack([torch.autograd.grad(f[:, k].sum(), v, retain_graph=k < 6)[0] for k in range(7)], 1))
    J = torch.cat(Js).float(); Jm = J.mean(0)
    print(phase_name, "consistency", dict(zip(NAMES7, np.round(torch.nn.functional.cosine_similarity(J, Jm[None], dim=2).mean(0).cpu().numpy(), 2))))
    P = torch.linalg.pinv(Jm)
    torch.save({"P": P.cpu(), "Jm": Jm.cpu(), "layer": 0, "features": NAMES7, "source": f"E49 early knobs ({phase_name})"},
               f"library/directions/early_{phase_name}_L0.pt")
    for name, data in (("TEST", TE), ("SWAP", SW)):
        if not data:
            continue
        for mag in (0.01, 0.02, 0.03, 0.05):
            g, o, side = [], [], []
            for i in range(0, len(data), 16):
                items = data[i:i + 16]; batch = bb(items)
                ang = np.random.default_rng(i).uniform(0, 2 * np.pi, len(items))
                f0 = feats7(run(batch, 0, torch.zeros(W, device=dev)))
                for b in range(len(items)):
                    pass
                # one random direction per batch element: do it per element via batched vectors
                dirs = torch.tensor(np.stack([np.cos(ang), np.sin(ang)], 1), device=dev, dtype=torch.float32)
                C = torch.zeros(len(items), 7, device=dev); C[:, :2] = mag * dirs
                f1 = feats7(run(batch, 0, C @ P.T))
                d = (f1 - f0)
                g += (((d[:, :2] * dirs).sum(1)) / mag).tolist()
                o += ((d[:, 0] * dirs[:, 1] - d[:, 1] * dirs[:, 0]).abs() * 100).tolist()
                side += ((d[:, 2].abs() * 100)).tolist()
            print(f"  {phase_name} {name} 10-step move {mag * 100:.0f} cm: gain {np.median(g):.2f} (IQR {np.percentile(g, 25):.2f}-{np.percentile(g, 75):.2f}), "
                  f"off-axis {np.median(o):.2f} cm, z side effect {np.median(side):.2f} cm", flush=True)
