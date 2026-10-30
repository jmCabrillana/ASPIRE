"""E71b (on-policy refit: teacher states + states visited by the v2-edited model). E71: CLOSED-FORM WEIGHT EDIT for a new layout (control view in weight space; no gradient training). Target: the value projection
of expert layer L11 (a cross-attention layer: it maps the prefix's cached values, incl. the instruction tokens, into the expert;
E69: a LoRA there alone relearns the layout). For holding chunks of the teacher's successes (kb, spatial_swap 2, eps 0-9):
J_i = d(endpoint x, y)/d(W_v) (one backward per obs and coordinate), wanted change = the lever's endpoint shift on that obs
(P8 @ tracked delta, measured). Minimum-norm edit: dW = J^T (J J^T + lam I)^-1 df. Evaluated offline on unseen eps 10-19 (fraction
of the lever shift, E50 metric) and saved as a composite (library/composites/swap2_L11v_closedform.pt) for the simulator."""
import sys, json
sys.path[:0] = ['library', '.']
import numpy as np, torch
sys.argv = [sys.argv[0], "0"]
exec(open("library/notes/lab/e42_action_knobs.py").read().split("TRAIN_T, TEST_T")[0])
from steerlib import knobs as KN
from steer.composite import Composite

LAYER = int(__import__("os").environ.get("LAYER", "11")); LAM = float(__import__("os").environ.get("LAM", "1e-3"))
K = KN.load("transport", 0); P8 = K["P"].to(dev)
Wmod = layers(p, "expert")[LAYER].self_attn.v_proj
W = Wmod.weight
print("v_proj", tuple(W.shape), flush=True)


def hold(eps, every, phase="hold_high"):
    out = []
    for e in eps:
        f = e if isinstance(e, str) else f"outputs/programs/dest_swap_kb/libero_spatial_swap__2/episode_{e}.npz"
        ep = lab.load(f); q = ep.data["robot0_gripper_qpos"][:, 0]
        logp = [x for x in json.load(open(f.replace(".npz", ".json")))["trace"]["log"] if x["key"] == "place"]
        pl = np.array(logp[0]["value"]["delta_cm"]) / 100 if logp else np.array([0.0, -0.156])   # on-policy eps: swap-2 offset
        if phase == "hold_high":
            sel = [i for i in range(len(ep)) if 0.0005 < q[i] < 0.03 and ep.data["robot0_eef_pos"][i, 2] > 1.0]
        elif phase == "hold_all":
            sel = [i for i in range(len(ep)) if 0.0005 < q[i] < 0.03]
        else:
            sel = [i for i in range(len(ep)) if q[i] >= 0.03 and not any(0.0005 < q[j] < 0.03 for j in range(i))]
        out += [(ep.obs(i), ep.instruction, pl if phase != "reach" else np.zeros(2)) for i in sel][::every]
    return out


def end2(items, v=None):
    b = bb([(o, i, 0) for o, i, _ in items])
    return feats(run(b, 0, v if v is not None else torch.zeros(P8.shape[0], device=dev)))[:, :2]


V2 = __import__("os").environ.get("V2", "1") == "1"
NF = 4 if V2 else 2                                               # v2: constrain x, y, z, grip (z, grip: zero change)
TR = (hold([0, 1, 3, 4, 5, 8], 2, "hold_all") + hold([0, 1, 3, 4, 5, 8], 2, "reach")) if V2 else hold([0, 1, 3, 4, 5, 8], 2)[:24]
ONP = [f"outputs/programs/composite_apply/libero_spatial_swap__2/episode_{e}.npz" for e in range(10)]
TR = TR + hold(ONP, 2, "hold_all") + hold(ONP, 3, "reach")     # E71b: + on-policy states of the v2-edited model (DAgger-style)
TE = hold(range(10, 20), 3)[:16]
print(len(TR), "train obs,", len(TE), "test obs", flush=True)
# wanted shift per train obs = the lever's shift
df = []
for i in range(0, len(TR), 8):
    ch = TR[i:i + 8]
    e0 = end2(ch)
    eL = torch.cat([end2([c], P8 @ torch.tensor([c[2][0], c[2][1], 0, 0, 0, 0, 0, 0], device=dev, dtype=torch.float32)) for c in ch])
    d = eL - e0
    d[[j for j, c in enumerate(ch) if not np.any(c[2])]] = 0.0     # reach obs: no change wanted
    df.append(torch.cat([d, torch.zeros(len(ch), NF - 2, device=dev)], 1))
df = torch.cat(df).detach()                                       # (n, NF)
ITERS = int(__import__("os").environ.get("ITERS", "1"))
W_orig = W.data.clone()
dW = torch.zeros_like(W, dtype=torch.float32)
target_end = None
for it in range(ITERS):
    W.data.copy_((W_orig.float() + dW).to(W.dtype))
    W.requires_grad_(True)
    rows, fcur = [], []
    for (o, ins, _) in TR:
        b = bb([(o, ins, 0)])
        torch.manual_seed(0)
        with torch.enable_grad():
            f = feats(p.policy._get_action_chunk(b, None))[0, [0, 1, 2, 6][:NF]]
            fcur.append(f.detach().float())
            for k in range(NF):
                g, = torch.autograd.grad(f[k], W, retain_graph=k < NF - 1)
                rows.append(g.detach().float().flatten())
    W.requires_grad_(False)
    J = torch.stack(rows); fcur = torch.stack(fcur)
    if target_end is None:
        target_end = fcur + df                                    # features wanted on the frozen model's observations
    y = (target_end - fcur).flatten()
    G = J @ J.T
    lam = LAM * G.diag().mean()
    dW = dW + (J.T @ torch.linalg.solve(G + lam * torch.eye(len(G), device=dev), y)).view_as(W)
    print(f"iter {it}: residual |y| {float(y.norm()):.4f}, |dW| / |W| {float(dW.norm() / W_orig.float().norm()):.4f}", flush=True)
W.data.copy_(W_orig)
W0 = W.data.clone()


def frac(items):
    out = []
    for c in items:
        e0 = end2([c]); eL = end2([c], P8 @ torch.tensor([c[2][0], c[2][1], 0, 0, 0, 0, 0, 0], device=dev, dtype=torch.float32))
        W.data.copy_((W0.float() + dW).to(W.dtype)); e1 = end2([c]); W.data.copy_(W0)
        s = (eL - e0)[0]
        if float(s @ s) > 1e-6:
            out.append(float((e1 - e0)[0] @ s / (s @ s)))
    return np.median(out)


print(f"closed-form L{LAYER} v_proj edit: TRAIN obs {frac(TR):.2f} of the lever shift, UNSEEN eps 10-19 {frac(TE):.2f}", flush=True)
assert torch.equal(W.data, W0)
name = [n for n, q in p.policy.named_parameters() if q is W][0]
Composite(deltas={name: dW.cpu()}, notes=f"E71 closed-form min-norm edit of expert L{LAYER} v_proj (swap 2, 24 obs, lam {LAM})").save(
    f"library/composites/swap2_L{LAYER}v_closedform_onpolicy.pt")
print("saved", name)
