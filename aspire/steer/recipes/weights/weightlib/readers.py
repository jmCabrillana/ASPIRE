"""Univariate reader probes. Fit on development folds only, evaluate on disjoint episodes."""

import numpy as np
from scipy.stats import rankdata
from .dataset import ROOT, rows, split_mask, atomic_npz
from .attribute import N


def labels(rr):
    continuous = {
        f"{name}_{axis}": np.array([r[name][i] for r in rr], float)
        for name in ("hand", "offset")
        for i, axis in enumerate("xyz")
    }
    binary = {
        k: np.array([r[k] for r in rr], float)
        for k in ("holding", "impending_close", "success")
    }
    for name in ("phase", "object", "destination"):
        for v in sorted(set(r[name] for r in rr)):
            binary[f"{name}={v}"] = np.array([r[name] == v for r in rr], float)
    return binary, continuous


def auc(x, y, train, test):
    """Direction chosen on train, rank ties averaged on test. x samples x neurons."""
    a, b = y[train], y[test]
    n1, n0 = b.sum(0), len(b) - b.sum(0)
    t1, t0 = a.sum(0), len(a) - a.sum(0)
    valid = (n1 * n0 * t1 * t0) > 0
    orient = np.sign((a - a.mean(0)).T @ x[train])
    ranks = rankdata(x[test], method="average", axis=0)
    score = (b.T @ ranks - (n1 * (n1 + 1) / 2)[:, None]) / np.maximum(
        (n1 * n0)[:, None], 1
    )
    return np.where(valid[:, None], 0.5 + orient * (score - 0.5), np.nan)


def r2(x, y, train, test):
    scores = []
    for a in y.T:
        tr, te = train & np.isfinite(a), test & np.isfinite(a)
        if not tr.any() or not te.any() or a[te].var() < 1e-16:
            scores.append(np.full(x.shape[1], np.nan))
            continue
        xm, ym = x[tr].mean(0), a[tr].mean()
        u = x[tr] - xm
        slope = (a[tr] - ym) @ u / np.maximum((u * u).sum(0), 1e-18)
        err = (x[te] - xm) * slope + (ym - a[te])[:, None]
        scores.append(1 - np.mean(err**2, axis=0) / a[te].var())
    return np.stack(scores)


def center(x, groups, train):
    """Remove train-only scene and instruction means, per column."""
    z = x.copy()
    for g in np.unique(groups):
        mask = groups == g
        if (train & mask).any():
            a = x[train & mask]
            z[mask] -= np.nansum(a, 0) / np.maximum(np.isfinite(a).sum(0), 1)
    return z


def average(a):
    count = np.isfinite(a).sum(0)
    return np.where(count > 0, np.nansum(a, 0) / np.maximum(count, 1), np.nan)


def probes(X, lang, paired, rr):
    fit = split_mask(rr)
    test = np.array([r["split"] == "test" for r in rr])
    # Split on episode id, so original/variant pairs cannot cross folds.
    fold = np.array([r["episode"] % 2 for r in rr])
    family = np.array([r["task"] % 3 for r in rr])
    groups = np.array([r["suite"] + str(r["task"]) for r in rr])
    binary, cont = labels(rr)
    y = np.stack(list(binary.values()), 1)
    z = np.stack(list(cont.values()), 1)
    data = {}
    for start in range(0, N, 1024):
        end = min(start + 1024, N)
        x = X[:, start:end].astype(float)
        # Language-specific averages for prefix, full call mean for expert.
        key = lang[:, start:end].astype(float) if end <= 40960 else x
        diff = paired[:, start:end].astype(float)
        if start >= 40960:
            key = x.copy()
            rev = np.array([r["suite"].endswith("_lan") for r in rr])
            key[rev] -= diff[rev]
        scores = {}

        def put(k, v):
            scores.setdefault(k, []).append(v)

        for k in range(2):
            tr, te = fit & (fold != k), fit & (fold == k)
            put("auc", auc(x, y, tr, te))
            put("r2", r2(x, z, tr, te))
            xc = center(x, groups, tr)
            put("within_auc", auc(xc, y[:, :3], tr, te))
            put("within_r2", r2(xc, center(z, groups, tr), tr, te))
            # Both matched orientations, so this is a paired concordance score.
            direction = np.sign(diff[tr].mean(0))
            put("word_paired", 0.5 + 0.5 * direction * np.sign(diff[te]).mean(0))
            a = np.concatenate([key, key + diff])  # original then paraphrase
            b = np.repeat([0.0, 1.0], len(rr))[:, None]
            put("word_auc", auc(a, b, np.tile(tr, 2), np.tile(te, 2))[0])
        for k in range(3):
            tr, te = fit & (family != k), fit & (family == k)
            put("family_auc", auc(x, y, tr, te))
        put("test_auc", auc(x, y, fit, test))
        put("test_r2", r2(x, z, fit, test))
        put(
            "word_test_paired",
            0.5 + 0.5 * np.sign(diff[fit].mean(0)) * np.sign(diff[test]).mean(0),
        )
        put("word_test_auc", auc(a, b, np.tile(fit, 2), np.tile(test, 2))[0])
        put("word_selectivity", diff[fit].mean(0) / np.maximum(diff[fit].std(0), 1e-12))
        # Standardized difference and standardized single-variable association.
        xf = x[fit]
        yf = y[fit]
        pos, neg = yf.sum(0), len(yf) - yf.sum(0)
        gap = yf.T @ xf / np.maximum(pos[:, None], 1) - (1 - yf).T @ xf / np.maximum(
            neg[:, None], 1
        )
        put(
            "selectivity",
            np.where(
                (pos * neg > 0)[:, None], gap / np.maximum(xf.std(0), 1e-12), np.nan
            ),
        )
        for k, v in scores.items():
            data.setdefault(k, []).append(average(np.array(v)).astype("f"))
        if start % 8192 == 0:
            print("reader columns", end)
    atomic_npz(
        ROOT / "readers.npz",
        binary=list(binary),
        continuous=list(cont),
        **{k: np.concatenate(v, axis=-1) for k, v in data.items()},
    )


def main():
    rr = rows()
    fit = split_mask(rr)
    files = sorted((ROOT / "act").glob("*.npz"))
    n = len(rr)
    seen = np.zeros(n, bool)
    X = np.empty((n, N), np.float16)
    paired = np.empty_like(X)
    lang = np.empty((n, 40960), np.float16)
    samples = np.empty((fit.sum(), N, 3), np.float16)
    peaks = np.empty_like(samples)
    actions, other = [np.empty((n, 50, 7), np.float32) for _ in range(2)]
    metrics = np.zeros((N, 3, 3), float)
    for path in files:
        with np.load(path) as d:
            ix = d["ids"]
            assert not seen[ix].any()
            seen[ix] = True
            X[ix] = d["post"]
            lang[ix] = d["lang"]
            metrics += d["metrics"]
            samples[fit.cumsum()[ix[fit[ix]]] - 1] = d["sample"][fit[ix]]
            peaks[fit.cumsum()[ix[fit[ix]]] - 1] = d["peak"][fit[ix]]
            actions[ix], other[ix] = d["actions"], d["other_actions"]
            sign = np.array([-1 if rr[i]["suite"].endswith("_lan") else 1 for i in ix])[
                :, None
            ]
            paired[ix, :40960] = (d["other_lang"].astype("f") - lang[ix]) * sign
            paired[ix, 40960:] = (
                d["other_post"][:, 40960:].astype("f") - X[ix, 40960:]
            ) * sign
            # Canonical keys for the original vs alternate wording classifier.
            reverse = ix[sign[:, 0] < 0]
            lang[reverse] -= paired[reverse, :40960]
    assert seen.all()
    metrics /= fit.sum()
    q, top, val, freq = [], [], [], []
    for i in range(0, N, 1024):
        block = samples[:, i : i + 1024].astype("f")
        q.append(np.quantile(block, [0.05, 0.5, 0.95, 0.99], axis=0).astype("f"))
        maxima = peaks[:, i : i + 1024].astype("f")
        ids = np.argsort(-maxima, axis=0)[:5]
        top.append(np.flatnonzero(fit)[ids])
        val.append(np.take_along_axis(maxima, ids, axis=0))
        freq.append(
            (abs(block) > np.sqrt(metrics[i : i + 1024, :, 1])).mean(0).astype("f")
        )
    atomic_npz(
        ROOT / "neurons.npz",
        mean=metrics[:, :, 0].astype("f"),
        rms=np.sqrt(metrics[:, :, 1]).astype("f"),
        positive=metrics[:, :, 2].astype("f"),
        quantile=np.concatenate(q, 1),
        top_id=np.concatenate(top, 1),
        top_value=np.concatenate(val, 1),
        above_rms=np.concatenate(freq),
    )
    del samples, peaks
    from .eval import features, extras

    atomic_npz(
        ROOT / "chunks.npz",
        actions=actions,
        other=other,
        features=features(actions),
        other_features=features(other),
        **extras(actions),
        **{"other_" + k: v for k, v in extras(other).items()},
    )
    probes(X, lang, paired, rr)


if __name__ == "__main__":
    main()
