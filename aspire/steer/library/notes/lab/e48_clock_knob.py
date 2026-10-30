"""E48: a CLOCK KNOB. The VLA plans the release as a countdown (trained scenes: release_at falls by 10.2 per 10-step re-plan);
in steered swap hovers the countdown freezes at ~32-36 (E47). Is the time-to-release a linear, steerable code at expert L0?
Feature clock = sum over the 50 steps of sigmoid(4 * gripper) (= number of steps before the release, differentiable), with the
endpoint x, y, z (50 steps) held fixed: P = pinv(J_mean of [x, y, z, clock]); command clock -10 / -20 / +10 steps.
Train: trained spatial holding chunks with 12 <= release_at <= 45 (tasks 0-4, 6, 8); test: tasks 5, 7, 9 and the swap hover
chunks of E47 (outputs/s3/e47.json). Measures: release_at shift, endpoint change, planned xy displacement in the first 10 steps
(does advancing the clock also bring the motion forward?)."""
import sys, glob, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
sys.argv = [sys.argv[0], "0"]
exec(open("library/notes/lab/e42_action_knobs.py").read().split("TRAIN_T, TEST_T")[0])


def feats4(nc):
    a = nc * STD + MEAN
    end = a[..., :3].clamp(-1, 1).sum(1) * 0.0095
    clock = torch.sigmoid(4 * a[..., 6]).sum(1, keepdim=True)
    return torch.cat([end, clock], 1)


def rel(c):
    o = np.where(c[:, 6] < 0)[0]
    return int(o[0]) if len(o) else 50


def hold_obs(tasks):
    out = []
    for t in tasks:
        for f in sorted(glob.glob(f"outputs/programs/rec10/libero_spatial__{t}/episode_*.npz")):
            ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]
            for i in range(len(ep)):
                if 0.0005 < q[i] < 0.03:
                    r = rel(lab.chunk(ep.obs(i), ep.instruction))
                    if 12 <= r <= 45:
                        out.append((ep.obs(i), ep.instruction, t))
    return out


TR, TE = hold_obs([0, 1, 2, 3, 4, 6, 8]), hold_obs([5, 7, 9])
rows = json.load(open("outputs/s3/e47.json"))
SW = []
for r in rows:
    if 20 <= r["release_at"] <= 45:
        f = f"outputs/programs/dest_swap_kb/libero_spatial_swap__{r['task']}/episode_{r['ep']}.npz"
        ep = lab.load(f); i = list(ep.data["t"]).index(r["t"])
        SW.append((ep.obs(i), ep.instruction, r["task"]))
print(len(TR), "train,", len(TE), "test,", len(SW), "swap hover obs", flush=True)
L = 0
width = layers(p, "expert")[L].mlp.down_proj.out_features
Js = []
for i in range(0, len(TR), 16):
    items = TR[i:i + 16]; batch = bb(items)
    v = torch.zeros(len(items), width, device=dev, requires_grad=True)
    f = feats4(run(batch, L, v, grad=True))
    Js.append(torch.stack([torch.autograd.grad(f[:, k].sum(), v, retain_graph=k < 3)[0] for k in range(4)], 1))
J = torch.cat(Js).float(); Jm = J.mean(0)
cos = torch.nn.functional.cosine_similarity(J, Jm[None], dim=2).mean(0).cpu().numpy()
print("consistency cos (x, y, z, clock):", np.round(cos, 2))
P = torch.linalg.pinv(Jm)
torch.save({"P": P.cpu(), "Jm": Jm.cpu(), "layer": 0, "features": ["x", "y", "z", "clock"], "source": "E48"},
           "library/directions/clock_L0.pt")


def evaluate(data, name):
    for dc in DOSES:
        ra, dend, d10 = [], [], []
        for i in range(0, len(data), 16):
            items = data[i:i + 16]; batch = bb(items)
            c = torch.tensor([0, 0, 0, dc], device=dev, dtype=torch.float32)
            nc0 = run(batch, L, torch.zeros(width, device=dev)); nc1 = run(batch, L, P @ c)
            for b in range(len(items)):
                a0 = (nc0[b] * STD + MEAN).float().cpu().numpy(); a1 = (nc1[b] * STD + MEAN).float().cpu().numpy()
                ra.append((rel(a0), rel(a1)))
                p0, p1 = A.path(a0), A.path(a1)
                dend.append(np.linalg.norm(p1[-1] - p0[-1]) * 100)
                d10.append((np.linalg.norm(p0[9, :2]) * 100, np.linalg.norm(p1[9, :2]) * 100))
        ra = np.array(ra); d10 = np.array(d10)
        print(f"{name:6s} clock {dc:+4d}: release_at median {np.median(ra[:, 0]):.0f} -> {np.median(ra[:, 1]):.0f} "
              f"(shift {np.median(ra[:, 1] - ra[:, 0]):+.0f}), P(<10) {(ra[:, 1] < 10).mean():.2f}; endpoint change {np.median(dend):.1f} cm; "
              f"planned xy in first 10 steps {np.median(d10[:, 0]):.1f} -> {np.median(d10[:, 1]):.1f} cm", flush=True)


from steerlib import analysis as A
DOSES = (-2, -4, -6, -8, 4)
evaluate(TE, "TEST")
evaluate(SW, "SWAP")
