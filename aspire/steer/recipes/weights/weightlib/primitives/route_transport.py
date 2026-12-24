"""route lens · primitive `route_transport`: multi-frame k/v transport of the state token AND every aligned language token
at the expert's odd cross-attention layers: (W + dW) s_r = W t_r for all rows r = (frame, token) pairs, where s_r is the
new-wording cache vector and t_r the trained-wording cache vector of the aligned token on the same frame; dW annihilates
span(protect). dW = W (T/|S| - A)^T (P A^T + ridge I)^-1 P (A unit sources, P sources minus protected span). Generalises
register_write (state token only) and read_as (single frame). Parameters: wording pair (via alignment), reference frames,
layers, ridge (regularises the m*(n+1) x m*(n+1) Gram system; the result depends on it), alpha. T == S -> dW = 0.
"""
import torch
from .route_phase_shift import transport, pname

ODD = (1, 3, 5, 7, 9, 11, 13, 15)


def build(model, S, T, protect=None, layers=ODD, ridge=0.1, alpha=1.0, ctrl="edit", seed=0):
    """S, T, protect: {'k': {layer: [rows,320]}, 'v': {...}}; ctrl: edit | opp | rand (dense, same norm) | shuffle
    (targets permuted across rows)."""
    params = dict(model.named_parameters())
    out = {}
    for w in "kv":
        for i in layers:
            name = pname(i, w)
            W = params[name].detach().float()
            s, t = S[w][i].float().to(W.device), T[w][i].float().to(W.device)
            if ctrl == "shuffle":
                g = torch.Generator().manual_seed(seed); t = t[torch.randperm(len(t), generator=g).to(t.device)]
            m = alpha * transport(W, s, t, None if protect is None else protect[w][i].float().to(W.device), design="dual", ridge=ridge)
            if ctrl == "opp":
                m = -m
            elif ctrl == "rand":
                g = torch.Generator().manual_seed(seed + 1000 + i + (500 if w == "v" else 0))
                v = torch.randn(m.shape, generator=g).to(m); m = v * (m.norm() / v.norm())
            out[name] = m.to(params[name].dtype).cpu()
    return {"deltas": out, "grow": [], "notes": f"route.transport layers={list(layers)} ridge={ridge} alpha={alpha} ctrl={ctrl}"}
