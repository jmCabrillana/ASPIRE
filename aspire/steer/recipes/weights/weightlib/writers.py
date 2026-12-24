"""Merge gradient shards and rank writers on development observations only."""

import numpy as np
from .dataset import ROOT, rows, atomic_npz, PHASES, split_mask
from .collect import gradient_ids
from .eval import SCALE
from .attribute import N


def summarize(x):
    z = np.abs(x)
    mean = x.mean(0)
    ab = z.mean(0)
    s = ab / SCALE
    return dict(
        mean=mean,
        abs_mean=ab,
        stderr=x.std(0, ddof=1) / np.sqrt(np.float32(len(x))),
        consistency=np.abs(np.sign(x).mean(0)),
        rms=np.sqrt((x * x).mean(0)),
        xtalk=np.stack([np.delete(s, j, axis=-1).max(-1) for j in range(8)], -1),
    )


def main():
    rr = rows()
    ids = gradient_ids(rr)
    assert split_mask(rr)[ids].all()
    ps = np.array([r["phase"] for r in rr])[ids]
    dest = {}
    for k in ("head", "contribution", "segment", "mass", "jacobian"):
        data = []
        ix = []
        for f in sorted((ROOT / "grad").glob("*.npz")):
            with np.load(f) as d:
                data.append(d[k])
                ix.extend(d["ids"])
        assert ix == ids
        x = np.concatenate(data)
        del data
        if k == "contribution":
            assert x.shape == (256, N, 8)
        for p in (*PHASES, "all"):
            subset = x[ps == p] if p != "all" else x
            if k == "mass":
                dest[p + "_" + k] = subset.mean(0)
            elif k == "jacobian":
                dest[p + "_" + k] = subset.mean(0)
                dest[p + "_abs_jacobian"] = np.abs(subset).mean(0)
            else:
                for metric, arr in summarize(subset).items():
                    dest[f"{p}_{k}_{metric}"] = arr
        del x, subset
    for p in PHASES:
        part = np.zeros((10, 2, 32768, 8), np.float32)
        for f in sorted((ROOT / "grad").glob("*.npz")):
            with np.load(f) as d:
                if "flow_" + p in d:
                    part += d["flow_" + p]
        part /= (ps == p).sum()
        np.testing.assert_allclose(
            part.sum((0, 1)),
            dest[p + "_contribution_mean"][40960:],
            rtol=0.0005,
            atol=0.00005,
        )
        dest["flow_" + p] = part
    for entity in ("head", "segment"):
        for tag in ("mean", "abs_mean", "stderr", "consistency", "rms", "xtalk"):
            dest["kv_" + entity + "_" + tag] = []
        for p in (*PHASES, "all"):
            # Group the three output heads before computing absolute values.
            x = np.concatenate(
                [np.load(f)[entity] for f in sorted((ROOT / "grad").glob("*.npz"))]
            )
            group = x.reshape(len(x), 160, 3, *x.shape[2:]).sum(2)
            for metric, arr in summarize(
                group[ps == p] if p != "all" else group
            ).items():
                dest["kv_" + entity + "_" + metric].append(arr)
    atomic_npz(ROOT / "writers.npz", ids=ids, phase=ps, **dest)
    print("counts", [(p, int((ps == p).sum())) for p in PHASES])


if __name__ == "__main__":
    main()
