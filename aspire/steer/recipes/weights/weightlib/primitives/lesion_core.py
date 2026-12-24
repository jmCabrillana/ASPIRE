"""Lesion lens primitives: scale (lesion / amplify) named MLP units or attention heads.

Flat unit ids follow the atlas: 0..40959 = VLM layer*2560+unit, 40960.. = expert layer*2048+unit.
Head ids: 15*block + local head, blocks 0-15 VLM, 16-31 expert.
build(...) returns {"deltas": {...}, "grow": []} as consumed by library/weights/apply.py.
"""
from collections import defaultdict
import torch

VLM = "model.vlm_with_expert.vlm.model.text_model.layers.{}"
EXP = "model.vlm_with_expert.lm_expert.layers.{}"
NV, WV, WE, HD = 40960, 2560, 2048, 64


def locate(i):
    i = int(i)
    if i < NV:
        return VLM.format(i // WV), i % WV
    return EXP.format((i - NV) // WE), (i - NV) % WE


def head_locate(h):
    b, j = divmod(int(h), 15)
    return (VLM.format(b) if b < 16 else EXP.format(b - 16)), j


def _gain_map(ids, gain):
    g = gain if hasattr(gain, "__len__") else [gain] * len(ids)
    assert len(g) == len(ids)
    return list(zip(ids, g))


@torch.no_grad()
def scale_units(model, sites, gain=0.0):
    """Multiply the down-projection column of each unit by gain (0 = lesion, 1 = no change, >1 = amplify).
    Exact: the unit's write is scaled at every token, every flow step."""
    by = defaultdict(list)
    for i, g in _gain_map(list(sites), gain):
        m, u = locate(i); by[m].append((u, float(g)))
    deltas = {}
    for m, lst in by.items():
        name = m + ".mlp.down_proj.weight"
        w = model.get_parameter(name)
        d = torch.zeros_like(w)
        for u, g in lst:
            if g != 1.0:
                d[:, u] = w[:, u] * (g - 1.0)
        if d.count_nonzero():
            deltas[name] = d.cpu()
    return {"deltas": deltas, "grow": [], "notes": "scale_units"}


def lesion_set(model, sites, scale=0.0):
    """Alias with lesion semantics: scale=0 removes, scale=1 is the null edit."""
    return scale_units(model, sites, scale)


@torch.no_grad()
def scale_heads(model, heads, gain=0.0):
    """Scale the o_proj input block (64 columns) of each query head."""
    by = defaultdict(list)
    for h, g in _gain_map(list(heads), gain):
        m, j = head_locate(h); by[m].append((j, float(g)))
    deltas = {}
    for m, lst in by.items():
        name = m + ".self_attn.o_proj.weight"
        w = model.get_parameter(name)
        d = torch.zeros_like(w)
        for j, g in lst:
            if g != 1.0:
                d[:, j * HD:(j + 1) * HD] = w[:, j * HD:(j + 1) * HD] * (g - 1.0)
        if d.count_nonzero():
            deltas[name] = d.cpu()
    return {"deltas": deltas, "grow": [], "notes": "scale_heads"}


@torch.no_grad()
def random_direction_like(model, sites, gain=0.0, seed=0):
    """Control: for each unit add a random vector with the same norm as the lesion delta (norm-matched random edit)."""
    p = scale_units(model, sites, gain); g = torch.Generator().manual_seed(seed)
    for k, d in p["deltas"].items():
        cols = d.abs().sum(0).nonzero().flatten()
        for c in cols:
            r = torch.randn(d.shape[0], generator=g).to(d.dtype)
            d[:, c] = r / r.norm() * d[:, c].float().norm().to(d.dtype)
    p["notes"] = "random_direction_like"
    return p


def build(model, sites=(), gain=0.0, heads=(), head_gain=0.0):
    """Primitive entry point: combined unit + head scaling."""
    out = {"deltas": {}, "grow": [], "notes": "lesion_core.build"}
    for p in ([scale_units(model, sites, gain)] if len(sites) else []) + ([scale_heads(model, heads, head_gain)] if len(heads) else []):
        for k, d in p["deltas"].items():
            out["deltas"][k] = out["deltas"].get(k, 0) + d
    return out


class SafeModel:
    """CPU stand-in exposing get_parameter() from the frozen safetensors file, so checkpoints can be built without a GPU."""
    PATH = "/home/jm/.cache/huggingface/hub/models--lerobot--smolvla_libero/snapshots/1611e7bf8e0769ca05e39c7604fdee32a96dd82d/model.safetensors"

    def __init__(self, path=None):
        from safetensors import safe_open
        self.f = safe_open(path or self.PATH, "pt")

    def get_parameter(self, name):
        return self.f.get_tensor(name).float()


def save(patch, path, notes=""):
    patch = dict(patch); patch["notes"] = notes or patch.get("notes", "")
    torch.save({k: patch[k] for k in ("deltas", "grow", "notes")}, path)
