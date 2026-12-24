"""sig_all.py: exact first-order signatures of EVERY expert unit (16 layers x 2048 MLP neurons, 16 layers x 15 attention heads) on the
8 chunk features, by autograd through the 10 flow steps (frozen SmolVLA, fixed noise). One backward per feature.
Units: MLP neuron n of layer L = additive delta on the down_proj input (all action tokens, all flow steps), signature per unit activation.
Head h of layer L = multiplicative gain (1+a) on that head's o_proj input slice, signature per unit a (a=1 doubles the head).
Also stores each neuron's RMS (over tokens, flow steps, observations). SEARCH split only: n10 files with even index, chunks 1,3,5.
Out: measured/sig_all.npz (S_mlp (8,16,2048) in command units, S_head (8,16,15), RMS (16,2048), split info)."""
import sys, os, json, numpy as np, torch; from pathlib import Path
H = Path(__file__).resolve().parent; A = H.parent; S = A.parents[1]; sys.path[:0] = [str(A.parent / "tools"), str(S)]
from votemix_core import Core, ob
REC = Path(os.environ.get("SIG_REC", S / "outputs/rec/n10")); FK = os.environ.get("SIG_FEATS", "e42"); TAG = os.environ.get("SIG_TAG", ""); STEP = .0095; F = ["x", "y", "z", "rx", "ry", "rz", "grip", "speed"]
CMD = dict(x=.03, y=.03, z=.03, rx=.3, ry=.3, rz=.3, grip=.5, speed=.05); sc = torch.tensor([CMD[f] for f in F]).cuda()
def feats_t(a):
    end = (a[..., :3] if FK == "e42" else a[:, :10, :3]).clamp(-1, 1).sum(1) * STEP; rot = a[:, :10, 3:6].sum(1)
    return torch.cat([end, rot, a[:, :10, 6].mean(1, keepdim=True), a[:, :10, :3].mean(1).norm(dim=1, keepdim=True)], 1)
def items_for(split):
    fs = sorted(REC.glob("*.npz")); out = []
    for k, f in enumerate(fs):
        if k % 2 != (0 if split == "search" else 1): continue
        d = {x: v for x, v in np.load(f).items()}
        n = len(d["t"]); idx = range(n) if os.environ.get("SIG_ALLCHUNKS") else ((1, 3, 5) if split == "search" else (2, 4, 6))
        for i in idx:
            if i < n: out.append((ob(d, i), str(d["instruction"])))
    return out
class Units:
    """installs additive neuron deltas D (16,2048) and head gains G (16,15) on the expert; both zero = frozen model."""
    def __init__(s, C):
        s.C = C; s.D = torch.zeros(16, 2048, device="cuda"); s.G = torch.zeros(16, 15, device="cuda"); s.rms = None; s.hs = []
        for L, lay in enumerate(C.xl):
            s.hs.append(lay.mlp.down_proj.register_forward_pre_hook(lambda m, a, L=L: s._mlp(L, a[0])))
            s.hs.append(lay.self_attn.o_proj.register_forward_pre_hook(lambda m, a, L=L: s._head(L, a[0])))
    def _mlp(s, L, x):
        if s.rms is not None: s.rms[L] += x.detach().float().pow(2).mean((0, 1)); s.cnt[L] += 1
        if getattr(s, "mx", None) is not None: s.mx[L] = torch.maximum(s.mx[L], x.detach().float().abs().amax((0, 1)))
        return (x + s.D[L].to(x.dtype),)
    def _head(s, L, x):
        sh = x.shape; return ((x.view(*sh[:-1], 15, 64) * (1 + s.G[L]).to(x.dtype)[:, None]).view(sh),)
    def zero(s): s.D = torch.zeros_like(s.D); s.G = torch.zeros_like(s.G)
    def remove(s): [h.remove() for h in s.hs]
if __name__ == "__main__":
    C = Core(); U = Units(C); it = items_for("search"); print("search obs", len(it), flush=True)
    U.rms = torch.zeros(16, 2048, device="cuda"); U.cnt = torch.zeros(16, device="cuda")
    SM = torch.zeros(8, 16, 2048, device="cuda"); SH = torch.zeros(8, 16, 15, device="cuda"); n = 0
    for i in range(0, len(it), 8):
        b = it[i:i + 8]; U.D = torch.zeros(16, 2048, device="cuda", requires_grad=True); U.G = torch.zeros(16, 15, device="cuda", requires_grad=True)
        f = feats_t(C.run(b, seed=0, bs=8, grad=True).float()).mean(0) / sc
        for j in range(8):
            gD, gG = torch.autograd.grad(f[j], [U.D, U.G], retain_graph=j < 7); SM[j] += gD * len(b); SH[j] += gG * len(b)
        n += len(b); print(i, flush=True)
    RMS = (U.rms / U.cnt[:, None]).sqrt()
    np.savez(A / "measured" / f"sig_all{TAG}.npz", S_mlp=(SM / n).cpu().numpy(), S_head=(SH / n).cpu().numpy(), RMS=RMS.cpu().numpy(), n_obs=n, split="search")
    print("saved", n)
