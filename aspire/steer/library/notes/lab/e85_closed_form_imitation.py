"""E85: TRAINING-FREE IMITATION EDIT. Closed-form minimum-norm edit dW of ONE matrix (expert L11 self_attn.v_proj, as E71) so that
the frozen VLA's predicted chunk reproduces what a teacher actually EXECUTED (E81b: beyond the capture radius what matters is the
near-term motion, not the 50-step endpoint). Per training observation, features: executed 10-step displacement x10, y10, z10 and the
50-step endpoint x, y (metres). Targets: holding chunks of the teacher's successful episodes -> the teacher's executed actions;
reach chunks -> the frozen prediction (no change). One Gauss-Newton step from W (+ ITERS-1 more), ridge LAM.
Env: FILES (space-separated npz of teacher successes), NAME (composite name), EVERY (subsample), ITERS, LAM."""
import os, sys
sys.path[:0] = ['library', '.']
import numpy as np, torch
sys.argv = [sys.argv[0], "0"]
exec(open("library/notes/lab/e42_action_knobs.py").read().split("TRAIN_T, TEST_T")[0])
from steer.composite import Composite
FILES = os.environ["FILES"].split(); NAME = os.environ.get("NAME", "cf_imit"); EVERY = int(os.environ.get("EVERY", "1"))
ITERS = int(os.environ.get("ITERS", "1")); LAM = float(os.environ.get("LAM", "1e-3")); LAYER = int(os.environ.get("LAYER", "11"))
Wmod = layers(p, "expert")[LAYER].self_attn.v_proj; W = Wmod.weight

def f5(nc):
    a = nc * STD + MEAN
    t = a[..., :3].clamp(-1, 1) * 0.0095
    return torch.cat([t[:, :10].sum(1), t.sum(1)[:, :2]], 1)          # x10, y10, z10, x50, y50

def f5_exec(acts):
    t = np.clip(acts[:, :3], -1, 1) * 0.0095
    return np.r_[t[:10].sum(0), t.sum(0)[:2]]

items = []      # (obs, instr, target or None)
for f in FILES:
    ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]
    for i in range(0, len(ep), EVERY):
        acts = ep.actions(i, 50)
        if len(acts) < 50: continue
        held = 0.0015 < q[i] < 0.03
        items.append((ep.obs(i), ep.instruction, f5_exec(acts) if held else None))
print(len(items), "obs,", sum(x[2] is not None for x in items), "holding (imitated)", flush=True)
W_orig = W.data.clone(); dW = torch.zeros_like(W, dtype=torch.float32); targets = None
for it in range(ITERS):
    W.data.copy_((W_orig.float() + dW).to(W.dtype)); W.requires_grad_(True)
    rows, cur = [], []
    for (o, ins, tg) in items:
        b = bb([(o, ins, 0)]); torch.manual_seed(0)
        with torch.enable_grad():
            f = f5(p.policy._get_action_chunk(b, None))[0]
            cur.append(f.detach().float())
            for k in range(5):
                g, = torch.autograd.grad(f[k], W, retain_graph=k < 4); rows.append(g.detach().float().flatten())
    W.requires_grad_(False)
    J = torch.stack(rows); cur = torch.stack(cur)
    if targets is None:
        targets = torch.stack([torch.tensor(tg, device=dev, dtype=torch.float32) if tg is not None else c for (_, _, tg), c in zip(items, cur)])
    y = (targets - cur).flatten()
    G = J @ J.T; lam = LAM * G.diag().mean()
    dW = dW + (J.T @ torch.linalg.solve(G + lam * torch.eye(len(G), device=dev), y)).view_as(W)
    hold = torch.tensor([tg is not None for _, _, tg in items], device=dev)
    r = (targets - cur)[hold]
    print(f"iter {it}: holding residual before step, cm: x10 {r[:,0].abs().mean()*100:.2f} y10 {r[:,1].abs().mean()*100:.2f} "
          f"z10 {r[:,2].abs().mean()*100:.2f} x50 {r[:,3].abs().mean()*100:.2f} y50 {r[:,4].abs().mean()*100:.2f}; |dW|/|W| {float(dW.norm()/W_orig.float().norm()):.3f}", flush=True)
# after-fit residual on the training obs
W.data.copy_((W_orig.float() + dW).to(W.dtype))
with torch.no_grad():
    after = []
    for (o, ins, tg) in items:
        torch.manual_seed(0); after.append(f5(p.policy._get_action_chunk(bb([(o, ins, 0)]), None))[0].float())
    after = torch.stack(after)
W.data.copy_(W_orig)
r = (targets - after)[hold]
print(f"after: holding residual cm: x10 {r[:,0].abs().mean()*100:.2f} y10 {r[:,1].abs().mean()*100:.2f} z10 {r[:,2].abs().mean()*100:.2f} "
      f"x50 {r[:,3].abs().mean()*100:.2f} y50 {r[:,4].abs().mean()*100:.2f}", flush=True)
name = [n for n, q in p.policy.named_parameters() if q is W][0]
Composite(deltas={name: dW.cpu()}, notes=f"E85 closed-form imitation edit of expert L{LAYER} v_proj from {len(FILES)} teacher successes").save(
    f"library/composites/{NAME}.pt")
print("saved", NAME)
