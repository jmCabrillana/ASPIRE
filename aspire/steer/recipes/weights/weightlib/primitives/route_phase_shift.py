"""route lens · primitive `phase_shift(alignment)` and its core `transport`.

Site: expert cross-attention k_proj (320x320) at odd expert layers (default 3, 7, 11, 15). These matrices re-project the
VLM's post-RoPE cached keys; expert keys get no further rotary, so the key phase is an absolute address of the prefix token.

transport(W, src, tgt, protect): closed-form sum of rank-one maps
    dW = alpha * sum_i  W (t_i - s_i) p_i^T / (p_i^T s_i),   p_i = s_i minus its projection on span(protect)   ('single')
so that (W + dW) s_i ~= W t_i for each listed source key s_i, and (W + dW) z = W z exactly for every z in span(protect).
phase_shift: t_i = R(d_i) s_i, the model's own rotary rotation by d_i positions in the first `band` frequency pairs, with
d_i = (trained position of token i) - (new position of token i) from a token alignment. Nothing is fitted.

build(model, ref_keys, offsets, protect, ...) -> {"deltas": {...}, "grow": [], "notes": str}   (library/weights/apply.py format)
"""
import difflib
import torch

LAYERS = (3, 7, 11, 15)
N_HEADS, HEAD_DIM, BASE = 5, 64, 10_000.0


def pname(i, which="k"):
    return f"model.vlm_with_expert.lm_expert.layers.{i}.self_attn.{which}_proj.weight"


def align_offsets(new_ids, trained_ids):
    """Offsets d (len(new_ids)+1, last = state token) so that new token i is read at trained position i + d_i.
    Equal blocks map 1:1; replaced blocks map proportionally; new-only (deleted-in-trained) tokens take the offset of
    the previous mapped token. The state token moves by len(trained) - len(new)."""
    new_ids, trained_ids = list(map(int, new_ids)), list(map(int, trained_ids))
    tgt = [None] * len(new_ids)
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=new_ids, b=trained_ids, autojunk=False).get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                tgt[i1 + k] = j1 + k
        elif op == "replace":
            for k in range(i2 - i1):
                tgt[i1 + k] = j1 + int(round(k * (j2 - j1) / max(i2 - i1, 1)))
    d, last = [], 0
    for i, t in enumerate(tgt):
        last = (t - i) if t is not None else last
        d.append(last)
    d.append(len(trained_ids) - len(new_ids))
    return d


def rope_rotate(k, d, band=8):
    """Rotate keys k [n, 5*64] by d [n] positions with the model's rotary angles, only in frequency pairs < band."""
    n = k.shape[0]
    x = k.reshape(n, N_HEADS, HEAD_DIM).double()
    half = HEAD_DIM // 2
    ts = BASE ** ((2.0 / HEAD_DIM) * torch.arange(half, dtype=torch.float64, device=k.device))
    ang = torch.as_tensor(d, dtype=torch.float64, device=k.device)[:, None] / ts[None]  # [n, half]
    ang[:, band:] = 0.0
    c, s = ang.cos()[:, None], ang.sin()[:, None]
    x1, x2 = x[..., :half], x[..., half:]
    y = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)
    return y.reshape(n, -1).to(k.dtype)


def _orth_remove(u, v):
    if v is None or not len(v):
        return u
    q = torch.linalg.qr(v.double().T).Q
    return (u.double() - (u.double() @ q) @ q.T).to(u.dtype)


def transport(W, src, tgt, protect=None, design="single", ridge=0.0):
    """Closed-form rank-|src| update of W [out,in] mapping each src row to W tgt row, annihilating span(protect)."""
    s = src.double()
    a = torch.nn.functional.normalize(s, dim=1)
    scale = s.norm(dim=1, keepdim=True)
    r = (tgt.double() / scale) - a  # change of the unit source key
    p = _orth_remove(a, protect)
    if design == "single":
        p = p / (p * a).sum(1, keepdim=True)
    elif design == "dual":  # reciprocal basis: each projector also annihilates the other source keys
        G = p @ a.T
        p = torch.linalg.solve(G + ridge * torch.eye(len(G), dtype=G.dtype, device=G.device), p)
    else:
        raise ValueError(design)
    return (W.double() @ r.T @ p).to(torch.float32)


def build(model, ref_keys, offsets, protect=None, layers=LAYERS, band=8, alpha=1.0, design="single", ctrl="edit", seed=0):
    """ref_keys {layer: [n,320]} keys entering expert k_proj for the n new-wording tokens (language + state) of one
    reference frame; offsets: n position shifts (align_offsets). protect {layer: [m,320]} keys to keep exactly.
    ctrl: 'edit' | 'opp' (sign flipped) | 'rand' (dense random matrix, same Frobenius norm) | 'shuffle' (offsets permuted)."""
    params = dict(model.named_parameters())
    d = torch.as_tensor(offsets, dtype=torch.float64)
    if ctrl == "shuffle":
        g = torch.Generator().manual_seed(seed)
        d = torch.cat([d[:-1][torch.randperm(len(d) - 1, generator=g)], d[-1:]])
    deltas = {}
    for i in layers:
        name = pname(i, "k")
        W = params[name].detach().float()
        s = ref_keys[i].float().to(W.device)
        t = rope_rotate(s, d.to(W.device), band)
        m = alpha * transport(W, s, t, None if protect is None else protect[i].float().to(W.device), design)
        if ctrl == "opp":
            m = -m
        elif ctrl == "rand":
            g = torch.Generator().manual_seed(seed + 1000 + i)
            v = torch.randn(m.shape, generator=g).to(m)
            m = v * (m.norm() / v.norm()) if m.norm() > 0 else torch.zeros_like(m)
        deltas[name] = m.to(params[name].dtype).cpu()
    return {"deltas": deltas, "grow": [],
            "notes": f"route.phase_shift layers={list(layers)} band={band} alpha={alpha} design={design} ctrl={ctrl}"}
