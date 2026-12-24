"""Resumable GPU atlas extraction. Each completed shard is an atomic NPZ."""

import argparse
from contextlib import contextmanager
from time import perf_counter
import json
import numpy as np
import torch
import torch.nn.functional as F
from .attribute import layers, attribute
from .eval import Evaluator
from .dataset import ROOT, item, rows, atomic_npz, split_mask, PHASES
from .kernel import fingerprint


def check_base(ev):
    expected = json.loads((ROOT / "pilot.json").read_text())["base"]
    if fingerprint(ev.core.pol) != expected:
        raise ValueError("base changed")


@torch.no_grad()
def weights(core):
    res = []
    for layer in layers(core):
        m = layer.mlp
        values = []
        for p in (m.gate_proj.weight, m.up_proj.weight, m.down_proj.weight.T):
            x = p.float()
            u = F.normalize(x)
            sim = u @ u.T
            sim.fill_diagonal_(-torch.inf)
            value, idx = sim.topk(3, dim=1)
            values.append((x.norm(dim=1), value, idx))
        res.append([torch.stack(v, 1).cpu().numpy() for v in zip(*values)])
    atomic_npz(
        ROOT / "weights.npz",
        **dict(
            zip(
                ("norm", "neighbor_cos", "neighbor_unit"),
                [np.concatenate(x) for x in zip(*res)],
            )
        ),
    )


@contextmanager
def trace(core, full):
    taps = [[[], [], []] for _ in range(32)]
    handles = []
    masks = []
    original = core.v.eager_attention_forward

    def attn(mask, b, d, q, k, v):
        if not masks:
            masks.append(mask.any(-1))
        return original(mask, b, d, q, k, v)

    core.v.eager_attention_forward = attn
    for layer, t in zip(layers(core), taps):
        m = layer.mlp
        if full:
            for mod, buf in zip((m.gate_proj, m.up_proj), t):
                handles.append(
                    mod.register_forward_hook(
                        lambda m, args, out, buf=buf: buf.append(out)
                    )
                )
        handles.append(
            m.down_proj.register_forward_pre_hook(
                lambda m, args, buf=t[2]: buf.append(args[0])
            )
        )
    try:
        yield taps, masks
    finally:
        for h in handles:
            h.remove()
        core.v.eager_attention_forward = original


@torch.no_grad()
def activation_batch(ev, rr, other=False):
    with trace(ev.core, not other) as (taps, masks):
        a = ev.run([item(r, other) for r in rr], bs=len(rr))
    # Sample a valid token uniformly for each replan, shared by all layers in a stack.
    b = len(rr)
    device = masks[0].device
    gen = torch.Generator(device=device).manual_seed(712 + rr[0]["id"])
    chosen = [
        torch.multinomial(masks[0].float(), 1, generator=gen).flatten(),
        torch.randint(500, (b,), device=device, generator=gen),
    ]
    ii = torch.arange(b, device=device)
    post, stats, samples, lang, peaks = [], [], [], [], []
    for i, t in enumerate(taps):
        metrics, example, mx = [], [], []
        for j, buf in enumerate(t):
            if not buf:
                continue
            x = torch.cat(buf, dim=1).float()
            buf.clear()
            if i < 16:
                valid = masks[0].unsqueeze(-1)
                count = valid.sum(1)
                x = x * valid
                if j == 2:
                    lang.append(
                        x[:, 128:-1].sum(1) / valid[:, 128:-1].sum(1).clamp_min(1)
                    )
            else:
                count = x.shape[1]
                assert count == 500
            avg = x.sum(1) / count
            if j == 2:
                post.append(avg)
            if not other:
                metrics.append(
                    torch.stack(
                        [avg, x.square().sum(1) / count, (x > 0).sum(1) / count], -1
                    )
                )
                example.append(x[ii, chosen[int(i >= 16)]])
                mx.append((x.masked_fill(~valid, -torch.inf) if i < 16 else x).amax(1))
        if not other:
            stats.append(torch.stack(metrics, -2))
            samples.append(torch.stack(example, -1))
            peaks.append(torch.stack(mx, -1))
    out = dict(
        actions=a,
        post=torch.cat(post, 1).half().cpu().numpy(),
        lang=torch.cat(lang, 1).half().cpu().numpy(),
    )
    if not other:
        out.update(
            metrics=torch.cat(stats, 1).cpu().numpy(),
            sample=torch.cat(samples, 1).half().cpu().numpy(),
            peak=torch.cat(peaks, 1).half().cpu().numpy(),
        )
    return out


def activations(ev, rr, bs, paired=True):
    out = {}
    for i in range(0, len(rr), bs):
        r = rr[i : i + bs]
        x = activation_batch(ev, r)
        if paired:
            x.update(
                {"other_" + k: v for k, v in activation_batch(ev, r, True).items()}
            )
        for k, v in x.items():
            if k == "metrics":
                out.setdefault(k, []).append(v[split_mask(r)].sum(0, dtype=np.float64))
            else:
                out.setdefault(k, []).append(v)
    return {
        k: sum(a).astype("f") if k == "metrics" else np.concatenate(a)
        for k, a in out.items()
    }


def gradient_ids(rr):
    """64 observations per phase, diversified across suite, task and trajectory."""
    rng = np.random.default_rng(882)
    indices = []
    for phase in PHASES:
        pool = {}
        for r, train in zip(rr, split_mask(rr)):
            if train and r["phase"] == phase:
                pool.setdefault((r["suite"], r["task"]), []).append(r["id"])
        for bucket in pool.values():
            rng.shuffle(bucket)
        want = min(64, sum(map(len, pool.values())))
        selected = []
        while len(selected) < want:
            keys = list(pool)
            rng.shuffle(keys)
            for k in keys:
                if pool[k] and len(selected) < want:
                    selected.append(pool[k].pop())
        indices.extend(selected)
    if len(indices) < 256:
        rest = sorted(set(np.flatnonzero(split_mask(rr))) - set(indices))
        indices.extend(rng.choice(rest, 256 - len(indices), replace=False).tolist())
    return sorted(indices, key=lambda i: (PHASES.index(rr[i]["phase"]), i))


def gradients(ev, rr, bs):
    out = {}
    aggregate = np.zeros((4, 10, 2, 32768, 8), np.float32)
    for i in range(0, len(rr), bs):
        r = rr[i : i + bs]
        d = attribute(ev, [item(z) for z in r], detail=True)
        for j, z in enumerate(r):
            aggregate[PHASES.index(z["phase"])] += d["flow"][:, j]
        for k, v in d.items():
            if k != "flow":
                out.setdefault(k, []).append(v)
    result = {k: np.concatenate(v) for k, v in out.items()}
    for j, p in enumerate(PHASES):
        if any(z["phase"] == p for z in rr):
            result["flow_" + p] = aggregate[j]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("act", "grad"))
    parser.add_argument("--bs", type=int)
    parser.add_argument("--limit", type=int, default=2700)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    start = perf_counter()
    rr = rows()
    act = args.mode == "act"
    ids = list(range(len(rr))) if act else gradient_ids(rr)
    chunk = 48 if act else 16
    bs = args.bs or (8 if act else 2)
    ev = Evaluator(bs=bs)
    check_base(ev)
    if act and not (ROOT / "weights.npz").exists():
        weights(ev.core)
    for i in range(
        args.start * chunk, min(len(ids), (args.stop or 10000) * chunk), chunk
    ):
        path = ROOT / args.mode / f"{i // chunk:03d}.npz"
        if path.exists():
            continue
        if perf_counter() - start > args.limit:
            break
        batch = [rr[j] for j in ids[i : i + chunk]]
        t = perf_counter()
        out = (activations if act else gradients)(ev, batch, bs)
        if not all(np.isfinite(x).all() for x in out.values()):
            raise ArithmeticError(path)
        atomic_npz(path, ids=ids[i : i + chunk], **out)
        print(
            path,
            "seconds",
            round(perf_counter() - t, 2),
            "peak",
            torch.cuda.max_memory_allocated(),
            ev.cost,
        )
        del out


if __name__ == "__main__":
    main()
