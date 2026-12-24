"""Pure patch builders and reversible installation on a SmolVLAPolicy."""

from __future__ import annotations

import hashlib
import io
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Sequence, TypedDict

import torch
from torch import Tensor, nn
from recipes.weights import apply as checkpoint
from steer import edit


class Growth(TypedDict):
    mlp: str
    gate: Tensor
    up: Tensor
    down: Tensor


class Patch(TypedDict):
    deltas: dict[str, Tensor]
    grow: list[Growth]
    notes: str


def inspect(model: nn.Module, prefix: str = "") -> dict:
    return {
        k: (tuple(p.shape), str(p.dtype))
        for k, p in model.named_parameters()
        if k.startswith(prefix)
    }


def slice(model: nn.Module, name: str, *indices) -> Tensor:
    return model.get_parameter(name).detach()[indices].clone()


def fingerprint(model: nn.Module) -> str:
    """Hash every state tensor, including shape, name, dtype and persistent buffers."""
    h = hashlib.sha256()
    for name, x in sorted(model.state_dict().items()):
        h.update(repr((name, tuple(x.shape), str(x.dtype))).encode())
        h.update(x.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
    return h.hexdigest()


def _tensor(x):
    x = x.detach().cpu().contiguous()
    if not x.is_floating_point() or not torch.isfinite(x).all():
        raise ValueError("patch must contain finite floating-point weights")
    return x


def merge_delta(
    *edits: Patch | dict[str, Tensor], allow_overlap: bool = False, notes: str = ""
) -> Patch:
    """Sum sparse changes in base coordinates. Reject double writes by default."""
    deltas, growth = {}, []
    for p in edits:
        for k, x in p.get("deltas", p).items():
            x = _tensor(x)
            if k in deltas:
                y = deltas[k]
                if x.shape != y.shape or (
                    not allow_overlap and torch.any((x != 0) & (y != 0))
                ):
                    raise ValueError(f"shape or overlapping coordinates: {k}")
                x = _tensor(x + y)
            deltas[k] = x.clone()
        growth.extend(p.get("grow", []))
    return Patch(deltas=deltas, grow=growth, notes=notes)


def diff(base: nn.Module, changed: nn.Module) -> Patch:
    """Compare parameters, including appended units. Return base-relative deltas."""
    a, b = dict(base.named_parameters()), dict(changed.named_parameters())
    if a.keys() != b.keys():
        raise ValueError("different parameter sets")
    growth, deltas = {}, {}
    for k, p in a.items():
        q = b[k].detach().to(p.device)
        if p.shape != q.shape:
            site, proj, _ = k.rsplit(".", 2)
            key = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down"}[proj]
            dim = int(key == "down")
            if (
                q.ndim != 2
                or q.shape[1 - dim] != p.shape[1 - dim]
                or q.shape[dim] <= p.shape[dim]
            ):
                raise ValueError(k)
            q, x = q.split([p.shape[dim], q.shape[dim] - p.shape[dim]], dim)
            growth.setdefault(site, {"mlp": site})[key] = _tensor(x)
        if not torch.equal(q, p):
            deltas[k] = _tensor(q.float() - p.detach().float())
    return Patch(deltas=deltas, grow=list(growth.values()), notes="diff")


def export(patch: Patch, path: str | Path) -> None:
    """Write a weights-only file, refusing to clobber an existing checkpoint."""
    with Path(path).open("xb") as f:
        torch.save(patch, f)


def apply(
    model: nn.Module, patch: Patch | Path | str, *, base: str | None = None
) -> Callable:
    if base and base != fingerprint(model):
        raise ValueError("wrong base checkpoint")
    p = patch if isinstance(patch, dict) else checkpoint.load(patch)
    # Check all sites before applying the first change.
    for k, x in p.get("deltas", {}).items():
        param = model.get_parameter(k)
        if (
            param.shape != x.shape
            or not torch.isfinite(_tensor(x).to(param.dtype)).all()
        ):
            raise ValueError(k)
    for g in p.get("grow", []):
        m = model.get_submodule(g["mlp"])
        n = g["gate"].shape[0]
        for key in ("gate", "up", "down"):
            lin = getattr(m, key + "_proj")
            shape = (lin.out_features, n) if key == "down" else (n, lin.in_features)
            if lin.bias is not None or _tensor(g[key]).shape != shape:
                raise ValueError(key)
    f = io.BytesIO()
    torch.save(p, f)
    f.seek(0)
    return checkpoint.apply_module(model, f)


def undo(restore: Callable) -> None:
    restore()


@contextmanager
def applied(model, patch, **kwargs):
    restore = apply(model, patch, **kwargs)
    try:
        yield model
    finally:
        undo(restore)


def _cols(w, ids):
    ids = list(ids)
    if not ids or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= w.shape[1]:
        raise ValueError("invalid column selection")
    return ids


def subtract_direction(
    model: nn.Module, name: str, ids: Sequence[int], d: Tensor, alpha: float = 1.0
) -> Patch:
    w = model.get_parameter(name).detach().float()
    ids = _cols(w, ids)
    d = d.to(w)
    if d.shape != (len(w),) or d.norm() == 0:
        raise ValueError("expected nonzero output direction")
    d = d / d.norm()
    delta = torch.zeros_like(w)
    delta[:, ids] = -alpha * torch.outer(d, d @ w[:, ids])
    return merge_delta({name: delta})


def redirect_key(
    model: nn.Module,
    name: str,
    K: Tensor,
    V: Tensor,
    C: Tensor | None = None,
    ridge: float = 0.0,
) -> Patch:
    w = model.get_parameter(name).detach()
    if K.ndim == V.ndim == 1 and ridge == 0:
        dx = edit.rank_one(w, K, V, C)
    else:
        dx = edit.multi(
            w, K.reshape(w.shape[1], -1), V.reshape(w.shape[0], -1), C, ridge
        )
    return merge_delta({name: dx})


def scale_units(
    model: nn.Module, mlp: str, ids: Sequence[int], gains: Tensor | float
) -> Patch:
    name = mlp + ".down_proj.weight"
    w = model.get_parameter(name).detach().float()
    ids = _cols(w, ids)
    delta = torch.zeros_like(w)
    delta[:, ids] = w[:, ids] * (torch.as_tensor(gains, device=w.device) - 1)
    return merge_delta({name: delta})


def append_swiglu(mlp: str, G: Tensor, U: Tensor, D: Tensor) -> Patch:
    if G.ndim != 2 or U.shape != G.shape or D.shape != G.T.shape:
        raise ValueError("expected (k,width), (k,width), (width,k)")
    g = Growth(mlp=mlp, gate=_tensor(G), up=_tensor(U), down=_tensor(D))
    return Patch(deltas={}, grow=[g], notes="append_swiglu")


def rewire_head(
    model: nn.Module,
    attn: str,
    head: int,
    *,
    Q: Tensor | None = None,
    K: Tensor | None = None,
    V: Tensor | None = None,
    O: Tensor | None = None,  # noqa: E741
) -> Patch:
    """Replace blocks, including all sibling heads for a shared K/V write."""
    m = model.get_submodule(attn)
    d = m.head_dim
    h, kv = m.q_proj.out_features // d, m.k_proj.out_features // d
    if h % kv or not 0 <= head < h:
        raise ValueError(head)
    group = head // (h // kv)
    ds = {}
    for key, val in zip("qkvo", (Q, K, V, O)):
        if val is None:
            continue
        name = f"{attn}.{key}_proj.weight"
        w = model.get_parameter(name).detach().float()
        i = group if key in "kv" else head
        x = w.T if key == "o" else w
        val = val.T if key == "o" else val
        if val.shape != (d, x.shape[1]):
            raise ValueError(key)
        dx = torch.zeros_like(x)
        dx[i * d : (i + 1) * d] = val.to(w) - x[i * d : (i + 1) * d]
        ds[name] = dx.T if key == "o" else dx
    return merge_delta(ds, notes=f"query {head}, shared KV group {group}")
