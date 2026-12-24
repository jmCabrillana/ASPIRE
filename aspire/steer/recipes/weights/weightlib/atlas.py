"""Read-only queries on the compact atlas. No model or simulator is loaded."""

from functools import lru_cache
import numpy as np
from .attribute import locate
from .eval import FEATURES
from .dataset import ROOT


@lru_cache(maxsize=24)
def _array(file, key):
    with np.load(ROOT / (file + ".npz")) as d:
        a = d[key]
    a.flags.writeable = False
    return a


def index(stack, layer, unit):
    if stack not in ("vlm", "expert") or not 0 <= layer < 16:
        raise ValueError((stack, layer))
    size, offset = (2560, 0) if stack == "vlm" else (2048, 40960)
    if not 0 <= unit < size:
        raise IndexError(unit)
    return offset + layer * size + unit


def inspect(stack, layer, unit):
    i = index(stack, layer, unit)
    result = {
        k: _array("neurons", k)[i] for k in ("mean", "rms", "positive", "above_rms")
    }
    result.update(
        {k: _array("neurons", k)[:, i] for k in ("quantile", "top_id", "top_value")}
    )
    result.update(
        {k: _array("weights", k)[i] for k in ("norm", "neighbor_unit", "neighbor_cos")}
    )
    result["writer"] = _array("writers", "all_contribution_mean")[i]
    return result


def writers(feature, phase="all", max_xtalk=np.inf, n=10):
    """Select on development mean absolute contributions, never on the test set."""
    j = FEATURES.index(feature)
    name = phase + "_contribution_"
    x = _array("writers", name + "abs_mean")[:, j]
    mean = _array("writers", name + "mean")[:, j]
    cross = _array("writers", name + "xtalk")[:, j]
    ids = np.flatnonzero(cross <= max_xtalk)
    return [
        dict(
            site=locate(i),
            mean=float(mean[i]),
            abs_mean=float(x[i]),
            xtalk=float(cross[i]),
        )
        for i in ids[np.argsort(-x[ids])[:n]]
    ]


def readers(label, min_auc=0.0, n=10):
    """Rank by cross-validation. Test numbers are annotations, not selection criteria."""
    if label == "wording":
        cv, test = [_array("readers", k) for k in ("word_auc", "word_test_auc")]
    else:
        binary = _array("readers", "binary").tolist()
        key = "auc" if label in binary else "r2"
        names = binary if key == "auc" else _array("readers", "continuous").tolist()
        cv, test = [
            _array("readers", k)[names.index(label)] for k in (key, "test_" + key)
        ]
    ids = np.flatnonzero(np.isfinite(cv) & (cv >= min_auc))
    return [
        dict(site=locate(i), cv=float(cv[i]), test=float(test[i]))
        for i in ids[np.argsort(-cv[ids])[:n]]
    ]
