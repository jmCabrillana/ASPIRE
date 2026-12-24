"""Does silencing a highly selective reader have a measurable action effect?"""

import numpy as np
import torch
from .dataset import ROOT, rows, item, atomic_npz, PHASES
from .atlas import readers, index
from .collect import check_base
from .eval import Evaluator, features, SCALE
from .validate import held_items, patch_units, random_like, contrast


def main():
    rr = rows()
    # One common sample for comparison across fit-ranked labels, irrespective of test score.
    test = [r for p in PHASES for r in held_items(rr, p, 8)]
    items = [item(r) for r in test]
    ev = Evaluator()
    check_base(ev)
    base = features(ev.run(items))
    labels = [
        "holding",
        "impending_close",
        "wording",
        "object=bowl",
        "destination=plate",
        *("phase=" + p for p in PHASES),
        *("hand_" + c for c in "xyz"),
        *("offset_" + c for c in "xyz"),
    ]
    rng = np.random.default_rng(472)
    ids, controls, delta, random_delta = [], [], [], []
    for label in labels:
        best = readers(label, min_auc=-np.inf, n=1)[0]
        i = index(*best["site"])
        j = random_like([i], rng)[0]
        dx = contrast(ev, items, patch_units(ev.core, [i]), base)
        control = contrast(ev, items, patch_units(ev.core, [j]), base)
        ids.append(i)
        controls.append(j)
        delta.append(dx)
        random_delta.append(control)
        print(
            label,
            i,
            best["cv"],
            best["test"],
            float(abs(dx / SCALE).mean()),
            float(abs(control / SCALE).mean()),
        )
    atomic_npz(
        ROOT / "checks" / "readers.npz",
        labels=labels,
        ids=[r["id"] for r in test],
        base=base,
        units=ids,
        controls=controls,
        delta=delta,
        random_delta=random_delta,
    )
    print(ev.cost, torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
