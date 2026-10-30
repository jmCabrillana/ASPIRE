"""E42: STRUCTURE OF THE MOTION CODE. Control view (as E40) for the WHOLE action, not only the planar endpoint.
Features of the predicted chunk (unnormalised): endpoint x, y, z (cumulative clipped translation, metres, 50 steps), early
rotation rx, ry, rz (sum of the first 10 rotation actions), gripper (mean gripper action of the first 10 steps, -1 open /
+1 close), speed (|mean translation| of the first 10 steps). For three phases (reach, transport, pre-release = the last two
chunks before the VLA opens the gripper) and expert layers L0/L4/L8:
 1. consistency of each feature's Jacobian row across observations (cos to the mean) and the rank of the stacked mean rows;
 2. closed-form knobs P = pinv(J_mean) (width x 8): moving ONE feature by a set amount on unseen tasks -> gain on that
    feature and cross-talk on the others (a small set of closed-form knobs covering the whole action?).
 3. the GRIPPER knob on pre-release observations: can a closed-form direction make the VLA open (release) on held objects?
Saves library/directions/knobs_<phase>_L<L>.pt. Usage: e42_action_knobs.py [layers]"""
import sys, glob, time, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
from steerlib import analysis as A
from steer.hooks import layers

LAYERS = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0, 4, 8]
NAMES = ["x", "y", "z", "rx", "ry", "rz", "grip", "speed"]
policy, lab, _ = A.load()
p = policy
dev = next(p.policy.parameters()).device
z0 = torch.zeros(1, 7, device=dev)
MEAN = p.post(z0).squeeze(0).float().to(dev)
STD = (p.post(z0 + 1).squeeze(0).float().to(dev) - MEAN)
for prm in p.policy.parameters():
    prm.requires_grad_(False)


def phase_obs(tasks, phase, per_ep=2):
    out = []
    for t in tasks:
        for f in sorted(glob.glob(f"outputs/programs/none/libero_spatial__{t}/episode_*.npz")) + \
                 sorted(glob.glob(f"outputs/programs/rec10/libero_spatial__{t}/episode_*.npz")):
            ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]
            hold = [i for i in range(len(ep)) if 0.0005 < q[i] < 0.03]
            if phase == "reach":
                idx = [i for i in range(len(ep)) if q[i] >= 0.03 and (not hold or i < hold[0])]
                idx = idx[1:]
            elif phase == "transport":
                idx = hold[1:-2]
            else:  # prerelease: last two holding chunks
                idx = hold[-2:]
            if not idx:
                continue
            idx = idx[:: max(1, len(idx) // per_ep)][:per_ep]
            out += [(ep.obs(i), ep.instruction, t) for i in idx]
    return out


def bb(items):
    bs = [p.batch(o, i) for o, i, _ in items]
    out = {k: torch.cat([b[k] for b in bs]) for k in bs[0] if k != "task"}; out["task"] = [b["task"][0] for b in bs]
    return p.policy._prepare_batch(p.pre(out))


def feats(nc):
    a = nc * STD + MEAN                                   # (B, 50, 7) unnormalised
    end = a[..., :3].clamp(-1, 1).sum(1) * 0.0095
    rot = a[:, :10, 3:6].sum(1)
    grip = a[:, :10, 6].mean(1, keepdim=True)
    speed = a[:, :10, :3].mean(1).norm(dim=1, keepdim=True)
    return torch.cat([end, rot, grip, speed], 1)          # (B, 8)


def run(batch, L, v, grad=False):
    def hook(m, inp, out):
        return out + v[:, None, :].to(out.dtype) if v.dim() == 2 else out + v.to(out.dtype)
    h = layers(p, "expert")[L].mlp.register_forward_hook(hook)
    try:
        torch.manual_seed(0)
        with torch.set_grad_enabled(grad):
            return p.policy._get_action_chunk(batch, None)
    finally:
        h.remove()


def jac(data, L, width):
    Js, F0 = [], []
    for i in range(0, len(data), 16):
        items = data[i:i + 16]; batch = bb(items)
        v = torch.zeros(len(items), width, device=dev, requires_grad=True)
        f = feats(run(batch, L, v, grad=True))
        rows = []
        for k in range(f.shape[1]):
            g, = torch.autograd.grad(f[:, k].sum(), v, retain_graph=k < f.shape[1] - 1)
            rows.append(g.detach())
        Js.append(torch.stack(rows, 1)); F0.append(f.detach())
    return torch.cat(Js).float(), torch.cat(F0).float()


TRAIN_T, TEST_T = [0, 1, 2, 3, 4, 6, 8], [5, 7, 9]
STEP = torch.tensor([0.08, 0.08, 0.05, 0.3, 0.3, 0.3, 1.0, 0.3], device=dev)   # test moves per feature
summary = {}
for phase in ("transport", "prerelease", "reach"):
    TR, TE = phase_obs(TRAIN_T, phase), phase_obs(TEST_T, phase)
    print(f"\n=== {phase}: {len(TR)} train obs, {len(TE)} test obs", flush=True)
    for L in LAYERS:
        t0 = time.time()
        width = layers(p, "expert")[L].mlp.down_proj.out_features
        J, F0 = jac(TR, L, width)
        Jm = J.mean(0)                                                   # (8, width)
        cos = torch.nn.functional.cosine_similarity(J, Jm[None], dim=2).cpu().numpy()   # (n, 8)
        Sm = torch.linalg.svdvals(Jm / Jm.norm(dim=1, keepdim=True)).cpu().numpy()
        P = torch.linalg.pinv(Jm)                                        # (width, 8)
        sd = F0.std(0)
        print(f"L{L} ({time.time() - t0:.0f} s) feature: consistency cos | natural sd | ||P col|| per unit", flush=True)
        for k, n in enumerate(NAMES):
            print(f"   {n:5s} cos {cos[:, k].mean():.2f} (min {cos[:, k].min():.2f})  sd {float(sd[k]):.3f}  |P| {float(P[:, k].norm()):.1f}")
        print(f"   singular values of the row-normalised mean Jacobian: {np.round(Sm, 2)}")
        # knob test on unseen tasks: move feature k by STEP[k], others asked to stay
        Jt, Ft = jac(TE, L, width)
        G = np.zeros((8, 8))
        for k in range(8):
            d = torch.zeros(8, device=dev); d[k] = STEP[k]
            res = []
            for i in range(0, len(TE), 16):
                items = TE[i:i + 16]; batch = bb(items)
                f0 = feats(run(batch, L, torch.zeros(width, device=dev)))
                f1 = feats(run(batch, L, P @ d))
                res.append((f1 - f0))
            dd = torch.cat(res).mean(0) / STEP                           # response per requested unit, scaled per feature
            G[k] = dd.cpu().numpy()
        print("   TEST knob response (row = knob moved by its step, col = feature change / that feature's step):")
        print("         " + " ".join(f"{n:>6s}" for n in NAMES))
        for k, n in enumerate(NAMES):
            print(f"   {n:5s} " + " ".join(f"{G[k, j]:6.2f}" for j in range(8)))
        summary[f"{phase}_L{L}"] = {"cos": cos.mean(0).round(3).tolist(), "sv": Sm.round(3).tolist(), "G": G.round(3).tolist()}
        torch.save({"P": P.cpu(), "Jm": Jm.cpu(), "layer": L, "where": "expert", "features": NAMES, "phase": phase,
                    "source": "E42 pinv of mean feature Jacobian (trained spatial 0-4,6,8)"},
                   f"library/directions/knobs_{phase}_L{L}.pt")
json.dump(summary, open("outputs/s3/e42_summary.json", "w"), indent=1)
