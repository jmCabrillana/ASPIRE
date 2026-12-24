"""First-order natural writer estimates with all flow steps in the graph."""

from __future__ import annotations
from contextlib import contextmanager
import numpy as np
import torch
from .eval import features, SCALE
from . import kernel

SEGMENTS = ("agentview", "wrist", "language", "state", "actions")
WIDTH = (2560, 2048)
N = 73728


def layers(core):
    return [*core.vl, *core.xl]


def locate(index):
    if not 0 <= index < N:
        raise IndexError(index)
    if index < 40960:
        return ("vlm", *divmod(int(index), 2560))
    return ("expert", *divmod(int(index) - 40960, 2048))


def site(core, i, part="mlp"):
    target = getattr(layers(core)[i], part)
    return next(name for name, m in core.pol.named_modules() if m is target)


def rank_columns(contrib, feature, *, k=10, max_xtalk=np.inf):
    """Rank by mean absolute natural effect in command units, with off-axis bound."""
    m = np.abs(contrib / SCALE).mean(0)
    other = np.delete(m, feature, axis=-1).max(-1)
    ok = np.flatnonzero(other <= max_xtalk)
    return ok[np.argsort(-m[ok, feature])[:k]]


def ablate(ev, items, indices, gain=0.0):
    """Single or grouped column ablation. Accept flat atlas ids."""
    groups = {}
    for index in indices:
        stack, layer, i = locate(index)
        groups.setdefault(layer + 16 * (stack == "expert"), []).append(i)
    if not groups:
        raise ValueError("no columns selected")
    c = ev.core
    p = kernel.merge_delta(
        *(
            kernel.scale_units(c.pol, site(c, layer), ids, gain)
            for layer, ids in groups.items()
        )
    )
    return ev.paired(items, p)


@torch.no_grad()
def decompose(mask, hd, q, k, v, prefix):
    """Shadow the eager implementation without changing its return or graph."""
    b, t, h, _ = q.shape
    g = h // k.shape[2]
    kk = k.repeat_interleave(g, 2).float().transpose(1, 2)
    vv = v.repeat_interleave(g, 2).transpose(1, 2)
    logits = (q.float().transpose(1, 2) @ kk.transpose(2, 3)) * hd**-0.5
    w = (
        logits.masked_fill(~mask[:, None], torch.finfo(torch.float32).min)
        .softmax(-1)
        .to(v.dtype)
    )
    valid = mask.any(-1)[:, None, :, None]
    w = w * valid
    bounds = (0, 64, 128, prefix - 1, prefix, k.shape[1])
    assert 129 < prefix <= k.shape[1] and k.shape[1] - prefix in (0, 50)
    parts, masses = [], []
    for a, z in zip(bounds, bounds[1:]):
        ws = w[..., a:z]
        masses.append(ws.float().sum((-2, -1)) / valid.sum((-2, -1)).clamp_min(1))
        parts.append((ws @ vv[:, :, a:z]).transpose(1, 2))
    return torch.stack(masses, -1), torch.stack(parts, 2)  # B,H,S and B,T,S,H,D


@contextmanager
def capture(core, segments):
    # Anchor gradients before the first QKV without tracking vision preprocessing.
    xs, hs = [[] for _ in range(32)], [[] for _ in range(32)]
    masses, parts = [[] for _ in range(32)], [[] for _ in range(32)]

    def anchor(_, args):
        if not args[0].requires_grad:
            return (args[0].detach().requires_grad_(),)

    hooks = [
        layer.input_layernorm.register_forward_pre_hook(anchor)
        for layer in (core.vl[0], core.xl[0])
    ]
    for i, layer in enumerate(layers(core)):
        for m, buf in [(layer.mlp.down_proj, xs[i]), (layer.self_attn.o_proj, hs[i])]:
            hooks.append(
                m.register_forward_pre_hook(
                    lambda _, args, buf=buf: buf.append(args[0])
                )
            )
    orig = core.v.eager_attention_forward
    count = 0
    prefix = 0

    def attend(mask, b, d, q, k, v):
        nonlocal count, prefix
        if not count:
            prefix = q.shape[1]
        i = count % 16 + 16 * (count >= 16)
        count += 1
        mass, part = decompose(mask, d, q, k, v, prefix)
        masses[i].append(mass)
        parts[i].append(part)
        return orig(mask, b, d, q, k, v)

    if segments:
        core.v.eager_attention_forward = attend
    try:
        yield xs, hs, masses, parts
    finally:
        for hook in hooks:
            hook.remove()
        if segments:
            core.v.eager_attention_forward = orig


@torch.no_grad()
def mode_energy(parts):
    """Per expert head/source energy of DCT modes 0, 1, 2 and total."""
    from recipes.weights.core import dctm

    basis = dctm(3).to(parts[16][0].device)
    summary = []
    for group in parts[16:]:
        # Each entry is B x 50 x source x head x width.
        x = torch.stack(group).float()
        projection = torch.einsum("kt,nbtshd->nbhskd", basis, x)
        low = projection.square().sum((0, 5))
        total = x.square().sum((0, 2, 5)).transpose(1, 2)
        summary.append(torch.cat((low, total[..., None]), -1))
    return torch.cat(summary, 1)


def attribute(ev, items, *, segments=True, detail=False):
    """One minibatch. Returns CPU arrays. Call repeatedly to bound live graphs.

    contribution = sum over calls and positions of activation * d(feature)/d(activation).
    jacobian = same sum without activation (unit additive offset everywhere).
    """
    b = len(items)
    with torch.enable_grad(), capture(ev.core, segments) as (xs, hs, masses, parts):
        a = ev.run(items, grad=True, bs=b)
        f = features(a)
    groups = xs + hs
    assert [len(g) for g in groups] == ([1] * 16 + [10] * 16) * 2
    flat = [x for g in groups for x in g]
    assert all(x.requires_grad for x in flat)
    result = {"actions": a.detach(), "features": f.detach()}
    if segments:
        result["mass"] = torch.cat([torch.stack(mm).mean(0) for mm in masses], 1)
    if detail and segments:
        result["dct_energy"] = mode_energy(parts)
    rows = {}
    for j in range(8):
        grads = torch.autograd.grad(
            f[:, j].sum(), flat, retain_graph=j < 7, allow_unused=True
        )
        ev.reverse(b)
        off = 0
        c, jac, hc, sc, flow = [], [], [], [], []
        for i, g in enumerate(groups):
            grad = grads[off : off + len(g)]
            off += len(g)
            # The final prefix block has no later prefix KV consumer.
            if any(d is None for d in grad) and i % 32 != 15:
                raise RuntimeError(f"unexpected disconnected group {i}")
            d = torch.stack(
                [torch.zeros_like(x) if y is None else y for x, y in zip(g, grad)]
            ).float()
            z = torch.stack([x.detach() for x in g]).float() * d
            if i < 32:
                c.append(z.sum((0, 2)))
                jac.append(d.sum((0, 2)))
                if detail and i >= 16:
                    flow.append(
                        torch.stack([z[:, :, :10].sum(2), z[:, :, 10:].sum(2)], 2)
                    )
            else:
                hd = ev.core.v.num_attention_heads
                hc.append(z.reshape(*z.shape[:3], hd, -1).sum((0, 2, 4)))
                if segments:
                    ds = d.reshape(*d.shape[:3], hd, -1)
                    s = sum(
                        torch.einsum("btshd,bthd->bhs", p.float(), dd)
                        for p, dd in zip(parts[i - 32], ds)
                    )
                    sc.append(s)
        for key, arr, axis in [
            ("contribution", c, 1),
            ("jacobian", jac, 1),
            ("head", hc, 1),
            ("segment", sc, 1),
            ("flow", flow, -1),
        ]:
            if arr:
                rows.setdefault(key, []).append(torch.cat(arr, axis))
        del grads
    for key, arr in rows.items():
        result[key] = torch.stack(arr, -1)
    return {k: x.float().cpu().numpy() for k, x in result.items()}
