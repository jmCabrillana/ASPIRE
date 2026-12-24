"""route lens · primitive `query_clock(delta)`: exact, input-independent rotary shift of the expert's queries.

Expert queries are RoPE'd AFTER q_proj, and rotations in each frequency pair commute, so left-multiplying q_proj by the
block rotation R(delta) gives  rope(R(delta) W_q h, t) = rope(W_q h, t + delta)  for EVERY input: the expert's query at
action index t addresses the cache as if it were at t + delta (equivalently, every prefix key is moved by -delta).
dW_q = (R(delta) - I) W_q at the chosen expert layers; band limits the rotated frequency pairs. delta = 0 -> dW = 0.
Cost per layer: 960x720 = 691,200 entries (q_proj is 15 heads x 64 = 960 out).
"""
import torch

N_Q_HEADS, HEAD_DIM, BASE = 15, 64, 10_000.0


def qname(i):
    return f"model.vlm_with_expert.lm_expert.layers.{i}.self_attn.q_proj.weight"


def rot_matrix(delta, band=32, heads=N_Q_HEADS, hd=HEAD_DIM):
    half = hd // 2
    ts = BASE ** ((2.0 / hd) * torch.arange(half, dtype=torch.float64))
    ang = float(delta) / ts
    ang[band:] = 0
    c, s = ang.cos(), ang.sin()
    blk = torch.zeros(hd, hd, dtype=torch.float64)
    i = torch.arange(half)
    blk[i, i] = c; blk[i + half, i + half] = c
    blk[i, i + half] = -s; blk[i + half, i] = s
    return torch.block_diag(*[blk] * heads)


def build(model, delta, layers=(1, 3, 5, 7, 9, 11, 13, 15), band=32, ctrl="edit", seed=0):
    params = dict(model.named_parameters())
    R = rot_matrix(delta, band)
    out = {}
    for i in layers:
        W = params[qname(i)].detach().double().cpu()
        if ctrl == "rand":  # random orthogonal block per pair with matched angle magnitude: rotate a random half of pairs
            g = torch.Generator().manual_seed(seed + i)
            D = (R - torch.eye(R.shape[0], dtype=torch.float64)) @ W
            v = torch.randn(D.shape, generator=g, dtype=torch.float64)
            D = v * (D.norm() / v.norm())
        else:
            D = (R - torch.eye(R.shape[0], dtype=torch.float64)) @ W
        out[qname(i)] = D.to(params[qname(i)].dtype)
    return {"deltas": out, "grow": [], "notes": f"route.query_clock delta={delta} layers={list(layers)} band={band} ctrl={ctrl}"}
