"""Predeclared M2 robustness checks on the same two development episodes."""

import numpy as np
import torch
from recipes.weights.apply import load
from .m2 import OUT, pairs, loss
from .eval import Evaluator, features
from .collect import check_base
from .kernel import applied, merge_delta
from .dataset import atomic_npz


def main():
    ev = Evaluator()
    check_base(ev)
    p = load(OUT / "vlm_projected.pt")
    name, dw = next(iter(p["deltas"].items()))
    d = torch.tensor(np.load(OUT / "fit.npz")["d0"])
    u = torch.randn(d.shape, generator=torch.Generator().manual_seed(823))
    u -= d * (u @ d)
    u /= u.norm()
    rotation = torch.outer(u, d @ dw)
    torch.testing.assert_close(
        rotation.norm(dim=0), dw.norm(dim=0), rtol=1e-5, atol=1e-7
    )
    patches = {
        "edited": p,
        "opposite": merge_delta({name: -dw}),
        "rotated": merge_delta({name: rotation}),
    }
    print("changed", int(dw.count_nonzero()), "norm", dw.norm().item())
    bad, good, ix = pairs(range(4, 6))
    _, retain, rx = pairs(range(4, 6), "libero_10")
    for seed in range(1, 6):
        path = OUT / f"noise{seed}.npz"
        if path.exists():
            continue
        ev.seed = seed
        result = dict(
            ix=ix, rx=rx, base=ev.run(bad), target=ev.run(good), old=ev.run(retain)
        )
        for tag, patch in patches.items():
            with applied(ev.core.pol, patch):
                result[tag] = ev.run(bad)
                result[tag + "_retention"] = ev.run(retain)
        atomic_npz(path, **result)
        for tag in patches:

            def err(x):
                return loss(features(result[x]), features(result["target"])).mean()

            print(
                seed,
                tag,
                1 - err(tag) / err("base"),
                "drift",
                loss(
                    features(result[tag + "_retention"]), features(result["old"])
                ).mean(),
            )
    print(ev.cost, torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
