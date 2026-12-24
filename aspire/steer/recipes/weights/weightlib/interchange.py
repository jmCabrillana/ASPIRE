"""Offline causal traces for M2. No model changes persist."""

from contextlib import contextmanager
import numpy as np
import torch
from .m2 import OUT, pairs, loss
from .eval import Evaluator, features
from .collect import check_base
from .dataset import atomic_npz


@contextmanager
def swap(core, which, segment="language", group=None):
    """Replace expert-visible projected prefix K/V and corresponding donor mask.

    In a matched batch [recipient,donor], use one KV group's donor columns
    or all five groups. Preserve state and action positions of the recipient.
    """
    original = core.v.eager_attention_forward
    count = 0
    n = None

    def f(mask, b, hd, q, k, v):
        nonlocal count, n
        if count == 0:
            n = q.shape[1]
        layer = count % 16
        count += 1
        if count <= 16 or layer not in which:
            return original(mask, b, hd, q, k, v)
        a, z = {
            "language": (128, n - 1),
            "vision": (0, 128),
            "state": (n - 1, n),
            "prefix": (0, n),
        }[segment]
        assert b % 2 == 0
        half = b // 2
        m = mask.clone()
        m[:half, :, a:z] = mask[half:, :, a:z]
        kk, vv = k.clone(), v.clone()
        kk[:half, a:z] = k[half:, a:z]
        vv[:half, a:z] = v[half:, a:z]
        changed = original(m, b, hd, q, kk, vv)
        if group is None:
            return changed
        base = original(mask, b, hd, q, k, v)
        stride = (q.shape[2] // k.shape[2]) * hd
        sl = slice(stride * group, stride * (group + 1))
        base[:half, :, sl] = changed[:half, :, sl]
        return base

    core.v.eager_attention_forward = f
    try:
        yield
    finally:
        core.v.eager_attention_forward = original


def main():
    ev = Evaluator()
    check_base(ev)
    d = np.load(OUT / "fit.npz")
    top = d["head"][:, 240:].reshape(-1, 16, 5, 3).sum(-1).mean(0)
    layer, group = np.unravel_index(top.argmax(), top.shape)
    bad, good, ix = pairs(range(4, 6))
    result = dict(ix=ix, selected=[layer, group])

    def run():
        blocks = [
            ev.run(bad[i : i + 4] + good[i : i + 4]) for i in range(0, len(ix), 4)
        ]
        return np.concatenate([a[: len(a) // 2] for a in blocks]), np.concatenate(
            [a[len(a) // 2 :] for a in blocks]
        )

    base, target = run()
    result.update(base=base, target=target)
    plans = [
        (name, range(16), name, None)
        for name in ("prefix", "vision", "language", "state")
    ]
    plans += [
        ("even", range(0, 16, 2), "language", None),
        ("odd", range(1, 16, 2), "language", None),
        ("group", [layer], "language", group),
        ("control", [layer], "language", (group + 1) % 5),
    ]
    plans += [(f"layer{i}", [i], "language", None) for i in range(16)]
    for tag, which, part, g in plans:
        with swap(ev.core, which, part, g):
            x, unchanged = run()
        np.testing.assert_allclose(unchanged, target, atol=2e-5, rtol=1e-4)
        result[tag] = x
        print(
            tag,
            1
            - loss(features(x), features(target)).mean()
            / loss(features(base), features(target)).mean(),
        )
    atomic_npz(OUT / "interchange.npz", **result)
    print(ev.cost, torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
