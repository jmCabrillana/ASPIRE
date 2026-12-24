"""route lens · primitive `register_write`: rewrite what the expert reads from the STATE token (the prefix's last token,
which attends to all language tokens and acts as an instruction register for the expert's odd cross-attention layers).

Site: expert k_proj and v_proj at odd layers (default 3, 7, 11, 15), state-token row only.
Reads: the state token's cached key/value under the new wording on m reference frames (S), and under the target wording (T).
Writes: (W + dW) S_j = W T_j for all m frames (minimum-norm reciprocal-basis solution, ridge-regularised), dW z = 0 for z in
span(protect) (known tasks' language+state keys/values). Closed form from activations; ridge is the only non-structural knob.
Null parameter: T == S -> dW = 0.
"""
import torch
from .route_phase_shift import transport, pname

LAYERS = (3, 7, 11, 15)


def build(model, S_k, T_k, S_v, T_v, protect_k=None, protect_v=None, layers=LAYERS, which="kv", ridge=1e-3, alpha=1.0,
          ctrl="edit", seed=0):
    params = dict(model.named_parameters())
    out = {}
    for i in layers:
        for w in which:
            name = pname(i, w)
            W = params[name].detach().float()
            S, T, P = (S_k, T_k, protect_k) if w == "k" else (S_v, T_v, protect_v)
            if ctrl == "shuffle":  # targets of other frames
                g = torch.Generator().manual_seed(seed); T = {j: T[j][torch.randperm(len(T[j]), generator=g)] for j in T}
            m = alpha * transport(W, S[i].float().to(W.device), T[i].float().to(W.device),
                                  None if P is None else P[i].float().to(W.device), design="dual", ridge=ridge)
            if ctrl == "opp":
                m = -m
            elif ctrl == "rand":
                g = torch.Generator().manual_seed(seed + 1000 + i + (500 if w == "v" else 0))
                v = torch.randn(m.shape, generator=g).to(m); m = v * (m.norm() / v.norm())
            out[name] = m.to(params[name].dtype).cpu()
    return {"deltas": out, "grow": [], "notes": f"route.register_write layers={list(layers)} which={which} ridge={ridge} alpha={alpha} ctrl={ctrl}"}
