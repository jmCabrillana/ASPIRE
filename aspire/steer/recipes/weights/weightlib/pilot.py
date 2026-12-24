"""Warm-up then time complete batched forward, VJP and ablation paths."""

import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from .eval import Evaluator, features, SCALE
from .attribute import attribute, site
from .kernel import applied, scale_units, fingerprint


def pilot_items():
    from recipes.weights.core import ep, ob

    items = []
    for task in range(6):
        for e in range(4):
            d = ep("libero_spatial", task, e)
            items.extend(
                (ob(d, i), str(d["instruction"])) for i in range(min(4, len(d["t"])))
            )
            if len(items) >= 64:
                return items[:64]
    raise RuntimeError("missing recordings")


def main():
    items = pilot_items()
    ev = Evaluator()
    c = ev.core
    report = dict(
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        base=fingerprint(c.pol),
        heads=c.v.num_attention_heads,
        kv=c.v.num_key_value_heads,
        n_parameters=sum(p.numel() for p in c.pol.parameters()),
    )
    print(report)

    def measure(name, fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = perf_counter()
        result = fn()
        torch.cuda.synchronize()
        dt = perf_counter() - t
        report[name] = dict(
            seconds=dt,
            peak_bytes=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            passes=vars(ev.cost).copy(),
        )
        print(name, report[name])
        Path("data/pilot_running.json").write_text(json.dumps(report, indent=2))
        return result

    measure("warmup", lambda: ev.run(items[:2]))
    base = measure("forward", lambda: ev.run(items))

    def gradient():
        out = []
        for i in range(0, len(items), 2):
            d = attribute(ev, items[i : i + 2], segments=True, detail=True)
            assert d["contribution"].shape == (2, 73728, 8)
            assert all(np.isfinite(x).all() for x in d.values())
            if not i:
                print({k: x.shape for k, x in d.items()})
                report["diagnostics"] = dict(
                    max_abs_mass_error=float(abs(d["mass"].sum(-1) - 1).max()),
                    head_segment_relative_error=float(
                        np.linalg.norm(d["segment"].sum(-2) - d["head"])
                        / np.linalg.norm(d["head"])
                    ),
                    flow_max_abs_error=float(
                        abs(d["flow"].sum((0, 2)) - d["contribution"][:, 40960:]).max()
                    ),
                    action_max_abs_batch_diff=float(abs(d["actions"] - base[:2]).max()),
                )
            if i % 8 == 0:
                print("gradient", i + 2)
            out.append(d["contribution"])
        return np.concatenate(out)

    z = measure("gradient", gradient)
    n = int(np.abs(z / SCALE).mean((0, 2)).argmax())
    from .attribute import locate

    stack, layer, u = locate(n)
    print("ablate", stack, layer, u)
    patch = scale_units(c.pol, site(c, layer + 16 * (stack == "expert")), [u], 0.0)

    def ablation():
        with applied(c.pol, patch):
            return ev.run(items)

    dx = features(measure("ablation", ablation)) - features(base)
    report["ablation"].update(
        index=n,
        mean_abs=abs(dx).mean(0).tolist(),
        cosine=float(
            np.sum(-dx * z[:, n]) / np.linalg.norm(dx) / np.linalg.norm(z[:, n])
        ),
    )
    assert fingerprint(c.pol) == report["base"]
    Path("data/pilot.json").write_text(json.dumps(report, indent=2))
    print("complete", report)


if __name__ == "__main__":
    main()
