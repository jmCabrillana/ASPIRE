"""Sink transplant: append one SwiGLU unit to VLM layer 3 that reproduces the keystone sink unit V3/962 on chosen tokens.

The keystone V3/962 fires ~300 on every ' the' token and writes residual dims 87/398, turning those tokens into attention
sinks (33-39% of VLM attention from layer 4 on). Reworded instructions without 'the' lose these sinks. This builds a new unit
  gate = up = s * r,   down = W_down[:, 962] * dose
with r = unit( mean_X h - mean_notX h ), h = layer-3 MLP input (post-attention RMSNorm), X = chosen token positions,
s = sqrt(target / (r.h_X)^2), so silu(s r.h)(s r.h) ~ target on X and ~0 elsewhere. Hand-designed from offline activations
(no fitting beyond two means). Returns a weights-only checkpoint dict for library/weights/apply.py."""
import torch

SITE = "model.vlm_with_expert.vlm.model.text_model.layers.3.mlp"
KEYSTONE = 962


@torch.no_grad()
def build(model, H, pos, valid=None, target=300.0, dose=1.0):
    """H: [B,S,960] layer-3 MLP inputs on construction frames; pos: list of sequence positions of the chosen tokens;
    valid: positions to contrast against (default all S not in pos). dose scales the write (0 = null edit)."""
    if dose == 0 or target == 0 or not pos:
        return {"deltas": {}, "grow": [], "notes": "sink transplant (null)"}
    H = H.float(); S = H.shape[1]
    others = [j for j in (valid if valid is not None else range(S)) if j not in set(pos)]
    hx = H[:, pos].reshape(-1, H.shape[-1]); ho = H[:, others].reshape(-1, H.shape[-1])
    r = hx.mean(0) - ho.mean(0); r = r / r.norm()
    a = (hx @ r).mean()
    s = (target / a ** 2) ** 0.5
    G = (s * r)[None]
    D = model.get_parameter(SITE + ".down_proj.weight").float()[:, KEYSTONE:KEYSTONE + 1].cpu() * dose
    return {"deltas": {}, "grow": [{"mlp": SITE, "gate": G.clone(), "up": G.clone(), "down": D}],
            "notes": f"sink transplant target={target} dose={dose} n_pos={len(pos)}"}


def activation(patch, H):
    """Offline check: the appended unit's activation on H [B,S,960]."""
    g = patch["grow"][0]
    return torch.nn.functional.silu(H.float() @ g["gate"][0].float()) * (H.float() @ g["up"][0].float())
