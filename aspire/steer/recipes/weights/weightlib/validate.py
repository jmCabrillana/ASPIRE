"""Predefined held-aside offline checks. No selection or fitting on test tasks."""

import numpy as np
import torch
from .dataset import ROOT, item, rows, PHASES, atomic_npz
from .attribute import attribute, locate, site, layers
from .eval import Evaluator, features, SCALE
from .collect import check_base
from .kernel import applied, scale_units, merge_delta, rewire_head


def patch_units(c, ids, gain=0.0):
    groups = {}
    for index in ids:
        stack, layer, u = locate(index)
        groups.setdefault(layer + 16 * (stack == "expert"), []).append(u)
    return merge_delta(
        *(scale_units(c.pol, site(c, j), us, gain) for j, us in groups.items())
    )


def patch_head(c, index, group=False):
    """Knock out outputs. A KV group corresponds to three adjacent query heads."""
    layer, h = divmod(int(index), 5 if group else 15)
    att = site(c, layer, "self_attn")
    m = layers(c)[layer].self_attn
    ids = range(h * 3, h * 3 + 3) if group else [h]
    zero = torch.zeros(m.o_proj.out_features, m.head_dim)
    return merge_delta(*(rewire_head(c.pol, att, i, O=zero) for i in ids))


def random_like(ids, rng):
    out = []
    for index in ids:
        stack, layer, num = locate(index)
        while True:
            new = int(index - num + rng.integers(2560 if stack == "vlm" else 2048))
            if new not in ids and new not in out:
                out.append(new)
                break
    return out


def contrast(ev, items, patch, ref):
    with applied(ev.core.pol, patch):
        return features(ev.run(items)) - ref


def held_items(rr, p, n=8):
    # One observation per trajectory where possible, round robin across suites.
    pool = {}
    for r in rr:
        if r["split"] == "test" and r["phase"] == p:
            pool.setdefault(r["suite"], {}).setdefault((r["task"], r["episode"]), r)
    rng = np.random.default_rng(741)
    result = []
    while len(result) < n and any(pool.values()):
        for s in sorted(pool):
            if pool[s] and len(result) < n:
                key = list(pool[s])[rng.integers(len(pool[s]))]
                result.append(pool[s].pop(key))
    if not result:
        raise ValueError(p)
    return result


def phase_check(ev, rr, p, w, bs):
    r = held_items(rr, p)
    print(p, "test", len(r))
    items = [item(z) for z in r]
    grad = [
        attribute(ev, items[i : i + bs], segments=False)
        for i in range(0, len(items), bs)
    ]
    z, h = [np.concatenate([d[k] for d in grad]) for k in ("contribution", "head")]
    ref = features(ev.run(items))
    rng = np.random.default_rng(438)
    data = dict(
        ids=[a["id"] for a in r],
        base=ref,
        batch_error=ref - np.concatenate([d["features"] for d in grad]),
    )
    rank = w[p + "_contribution_abs_mean"]
    top = np.argsort(-rank, axis=0)[:4].T
    cache = {}
    for j, ids in enumerate(top):
        for kind, units in [
            ("unit", ids[:1]),
            ("group", ids),
            ("control", random_like(ids, rng)),
        ]:
            key = tuple(units)
            if key not in cache:
                cache[key] = contrast(ev, items, patch_units(ev.core, units), ref)
            data[kind + str(j) + "_ids"] = units
            data[kind + str(j) + "_delta"] = cache[key]
            data[kind + str(j) + "_pred"] = -z[:, units].sum(1)
        print(p, j, ids, "single mean abs", abs(data[f"unit{j}_delta"][:, j]).mean())
    for group in (False, True):
        key = "kv" if group else "head"
        rank = (
            w["kv_head_abs_mean"][PHASES.index(p)] if group else w[p + "_head_abs_mean"]
        )
        # Top global and top prefix head by mean absolute effect in command units.
        for stack, part in enumerate(np.split(rank, 2)):
            idx = int((part / SCALE).mean(-1).argmax() + len(part) * stack)
            ids = list(range(idx * 3, idx * 3 + 3)) if group else [idx]
            label = key + str(stack)
            data[label + "_ids"] = ids
            data[label + "_pred"] = -h[:, ids].sum(1)
            data[label + "_delta"] = contrast(
                ev, items, patch_head(ev.core, idx, group), ref
            )
    return data


def main():
    rr = rows()
    ev = Evaluator(bs=4)
    check_base(ev)
    with np.load(ROOT / "writers.npz") as w:
        for p in PHASES:
            path = ROOT / "checks" / (p + ".npz")
            if not path.exists():
                data = phase_check(ev, rr, p, w, 4)
                atomic_npz(path, **data)
                print(p, ev.cost, torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
