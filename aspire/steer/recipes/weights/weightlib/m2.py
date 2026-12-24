"""Matched language diagnosis. Development-only discovery and independent confirmation."""

from contextlib import contextmanager
import json
import numpy as np
import torch
from .eval import Evaluator, features, SCALE
from .attribute import layers, site, locate
from .dataset import episode, KEYS, atomic_npz, ROOT
from .validate import patch_units, random_like
from .kernel import subtract_direction, applied, export
from .collect import check_base
from .schema import Entry

OUT = ROOT / "m2"


def pairs(eps, source="libero_10_lan"):
    with np.load(episode("libero_10", 4, 0)) as d:
        teacher = str(d["instruction"])
    with np.load(episode("libero_10_lan", 4, 0)) as d:
        failure = str(d["instruction"])
    bad, good, ix = [], [], []
    for e in eps:
        with np.load(episode(source, 4, e)) as d:
            arr = {k: d[k] for k in KEYS}
            for i in (0, 1, 2, 3, 4, 5, 8, 12):
                if i >= len(d["t"]):
                    continue
                obs = {k: x[i] for k, x in arr.items()}
                bad.append((obs, failure))
                good.append((obs, teacher))
                ix.append((e, i))
    return bad, good, ix


@contextmanager
def tape(c):
    saved = [[] for _ in range(32)]
    heads = [[] for _ in range(32)]
    hooks = []

    def anchor(_, args):
        if not args[0].requires_grad:
            return (args[0].detach().requires_grad_(),)

    for block in (c.vl[0], c.xl[0]):
        hooks.append(block.input_layernorm.register_forward_pre_hook(anchor))
    for i, m in enumerate(layers(c)):

        def save(_, args, y, i=i):
            # Protect the pre-residual value against in-place addition.
            saved[i].append((args[0].detach(), y))
            return y.clone()

        hooks.append(m.mlp.down_proj.register_forward_hook(save))
        hooks.append(
            m.self_attn.o_proj.register_forward_pre_hook(
                lambda _, args, i=i: heads[i].append(args[0])
            )
        )
    try:
        yield saved, heads
    finally:
        for h in hooks:
            h.remove()


def diagnose(ev, bad, good, bs=2):
    """One VJP of half squared paired E42 distance. No weight optimization."""
    c = ev.core
    target = features(ev.run(good, bs=bs))
    all_scores, all_heads, base = [], [], []
    # Store low-rank factors for candidate direction fitting, on host.
    factors = [[] for _ in range(32)]
    for start in range(0, len(bad), bs):
        batch = bad[start : start + bs]
        with tape(c) as (saved, heads):
            a = ev.run(batch, bs=bs, grad=True)
            f = features(a)
        base.append(f.detach().cpu().numpy())
        loss = (
            0.5
            * (
                (f - torch.as_tensor(target[start : start + bs], device=f.device))
                / torch.as_tensor(SCALE, device=f.device)
            )
            .square()
            .sum()
        )
        ys = [y for g in saved for _, y in g] + [h for g in heads for h in g]
        grads = iter(torch.autograd.grad(loss, ys, allow_unused=True))
        ev.reverse(len(batch))
        score, hs = [], []
        for i, g in enumerate(saved):
            w = layers(c)[i].mlp.down_proj.weight.detach().float()
            z = 0
            for x, y in g:
                d = next(grads)
                if d is None:
                    assert i == 15
                    d = torch.zeros_like(y)
                z = z + (x.float() * (d.float() @ w)).sum(1)
                factors[i].append((x.half().cpu(), d.float().cpu()))
            score.append(z)
        for i, g in enumerate(heads):
            z = 0
            for x in g:
                d = next(grads)
                if d is None:
                    assert i == 15
                    d = torch.zeros_like(x)
                z = z + (x.detach().float() * d.float()).reshape(
                    len(batch), -1, 15, 64
                ).sum((1, 3))
            hs.append(z)
        all_scores.append(torch.cat(score, 1).cpu().numpy())
        all_heads.append(torch.cat(hs, 1).cpu().numpy())
        print("fit", start + len(batch), ev.cost, torch.cuda.max_memory_allocated())
    score = np.concatenate(all_scores)
    mean = score.mean(0)
    # Best one-dimensional projection for each layer under a fixed top-8 set.
    candidates = []
    off = 0
    for i, g in enumerate(factors):
        w = layers(c)[i].mlp.down_proj.weight.detach().float()
        ids = np.argsort(-mean[off : off + w.shape[1]])[:8]
        # d^T sum_token (grad_h (W_S a_S)^T) d. Symmetrize and solve on CPU.
        dg = sum(
            (a[:, :, ids].reshape(-1, 8).float().T @ grad.flatten(0, 1))
            for a, grad in g
        ) / len(bad)
        mat = w[:, ids.tolist()].cpu() @ dg
        from scipy.linalg import eigh

        value, v = eigh(
            ((mat + mat.T) * 0.5).numpy(), subset_by_index=[len(w) - 1, len(w) - 1]
        )
        candidates.append(
            dict(
                layer=i,
                ids=(ids + off).tolist(),
                score=float(mean[ids + off].sum()),
                projected=float(value[0]),
                direction=v[:, -1],
            )
        )
        off += w.shape[1]
    assert off == 73728
    return dict(
        target=target,
        base=np.concatenate(base),
        score=score,
        head=np.concatenate(all_heads),
        ids=[x["ids"] for x in candidates],
        group_score=[x["score"] for x in candidates],
        projected=[x["projected"] for x in candidates],
        **{f"d{x['layer']}": x["direction"] for x in candidates},
    )


def edits(ev, d):
    c = ev.core
    rng = np.random.default_rng(701)
    for stack, a in (("vlm", 0), ("expert", 16)):
        for kind in ("group_score", "projected"):
            layer = int(d[kind][a : a + 16].argmax() + a)
            ids = d["ids"][layer].tolist()
            name = site(c, layer) + ".down_proj.weight"
            if kind == "group_score":
                for tag, units, gain in (
                    ("single", ids[:1], 0.0),
                    ("group", ids, 0.0),
                    ("opposite", ids, 2.0),
                    ("random", random_like(ids, rng), 0.0),
                ):
                    yield stack + "_" + tag, name, units, patch_units(c, units, gain)
            else:
                vec = torch.from_numpy(d[f"d{layer}"])
                units = [locate(i)[2] for i in ids]
                for tag, direction in (
                    ("projected", vec),
                    ("random_direction", torch.tensor(rng.normal(size=len(vec)))),
                ):
                    yield (
                        stack + "_" + tag,
                        name,
                        ids,
                        subtract_direction(c.pol, name, units, direction),
                    )


def loss(f, teacher):
    return np.square((f - teacher) / SCALE).mean(-1)


def trial(ev, d):
    # Held-apart reworded trajectories and trained trajectories, identical noise.
    bad, good, ix = pairs(range(4, 6))
    _, retain, rx = pairs(range(4, 6), "libero_10")
    base, target, old = [ev.run(b) for b in (bad, good, retain)]
    out = dict(base=base, target=target, old=old, ix=ix, rx=rx)
    ref = loss(features(base), features(target))
    summary = {}
    for tag, site_name, ids, p in edits(ev, d):
        with applied(ev.core.pol, p):
            after = ev.run(bad)
            retention = ev.run(retain)
        dist = loss(features(after), features(target))
        drift = loss(features(retention), features(old))
        score = 1 - dist.mean() / ref.mean()
        print(
            tag,
            site_name,
            ids,
            "relative MSE reduction",
            score,
            "retention drift",
            drift.mean(),
        )
        summary[tag] = dict(
            site=site_name,
            ids=ids,
            reduction=float(score),
            drift=float(drift.mean()),
            baseline=float(ref.mean()),
            new=float(dist.mean()),
        )
        out[tag] = after
        out[tag + "_retention"] = retention
        if tag.endswith(("_single", "_group", "_projected")):
            path = OUT / (tag + ".pt")
            if not path.exists():
                export(p, path)
            entry = Entry(
                tag,
                json.loads((ROOT / "pilot.json").read_text())["base"],
                site_name,
                "subtract_direction" if tag.endswith("_projected") else "scale_units",
                str(path),
                [locate(i)[2] for i in ids],
                effect=summary[tag],
                validity=dict(tasks=["libero_10_lan:4"], episodes=[4, 5]),
                evidence=dict(
                    offline="data/m2/trial.npz", controls="data/m2/results.json"
                ),
                status="offline" if score > 0 else "negative",
            )
            if not path.with_suffix(".json").exists():
                entry.save(path.with_suffix(".json"))
    atomic_npz(OUT / "trial.npz", **out)
    (OUT / "results.json").write_text(json.dumps(summary, indent=2))


def main():
    ev = Evaluator()
    check_base(ev)
    OUT.mkdir(parents=True, exist_ok=True)
    fp = OUT / "fit.npz"
    if not fp.exists():
        bad, good, ix = pairs(range(4))
        result = diagnose(ev, bad, good)
        atomic_npz(fp, ix=ix, **result)
    with np.load(fp) as d:
        if not (OUT / "results.json").exists():
            trial(ev, d)
    print("cost", ev.cost, torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
