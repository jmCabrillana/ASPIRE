"""Weights-only checkpoints for SmolVLA. A checkpoint is a torch file holding ONLY:
  {"deltas": {param_name: tensor},        added to SmolVLAPolicy parameters (names as in policy.named_parameters())
   "grow":   [{"mlp": module_name, "gate": (k, in), "up": (k, in), "down": (out, k)}],   k appended SwiGLU units per entry
   "notes":  str}
module_name is a SwiGLU MLP with gate_proj / up_proj / down_proj (e.g. "model.vlm_with_expert.lm_expert.layers.4.mlp").
apply_module(policy, path) -> undo()   offline (returns a function that restores the frozen model)
apply_ctx(ctx, path)                   in a simulator episode (restored after it); used by weights_program.py only
stats(policy, path)                    changed / added weights and their share of the model"""
import torch, torch.nn as nn

def load(path):
    d = torch.load(path, map_location="cpu", weights_only=True)   # agent-written file: tensors only, no pickled code
    bad = set(d) - {"deltas", "grow", "notes"}
    assert not bad, f"checkpoint may hold only deltas, grow, notes (found {bad})"
    return d

def _grown(lin, extra, dim):
    W = torch.cat([lin.weight.data, extra.to(lin.weight.device, lin.weight.dtype)], dim=dim)
    assert lin.bias is None, "biased MLPs are not supported"
    new = nn.Linear(W.shape[1], W.shape[0], bias=False, device=W.device, dtype=W.dtype); new.weight.data.copy_(W); new.requires_grad_(False)
    return new

@torch.no_grad()
def apply_module(policy, path):
    d = load(path); params = dict(policy.named_parameters()); mods = dict(policy.named_modules()); saved, swapped = [], []
    for name, dl in d.get("deltas", {}).items():
        p = params[name]; assert p.shape == dl.shape, (name, p.shape, dl.shape); saved.append((p, p.detach().clone())); p.add_(dl.to(p.device, p.dtype))
    for g in d.get("grow", []):
        mlp = mods[g["mlp"]]
        for nm, key, dim in (("gate_proj", "gate", 0), ("up_proj", "up", 0), ("down_proj", "down", 1)):
            old = getattr(mlp, nm); swapped.append((mlp, nm, old)); setattr(mlp, nm, _grown(old, g[key], dim))
    def undo():
        with torch.no_grad():
            for p, s in reversed(saved): p.copy_(s)
        for mlp, nm, old in reversed(swapped): setattr(mlp, nm, old)
    return undo

def apply_ctx(ctx, path):
    ctx.memory["_weights_undo"] = apply_module(ctx.vla, path)

def stats(policy, path):
    d = load(path); total = sum(p.numel() for p in policy.parameters())
    changed = sum(int(t.count_nonzero()) for t in d.get("deltas", {}).values())
    added = sum(g["gate"].numel() + g["up"].numel() + g["down"].numel() for g in d.get("grow", []))
    units = sum(g["gate"].shape[0] for g in d.get("grow", []))
    return dict(changed=changed, added=added, appended_units=units, share=(changed + added) / total)
