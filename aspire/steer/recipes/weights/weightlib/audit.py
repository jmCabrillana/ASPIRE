"""Check completeness, identifier provenance, disjointness, numerical identities and size."""

import json
from pathlib import Path
from collections import Counter
import numpy as np
from .dataset import ROOT, rows, episode, design, split_mask, PHASES
from .collect import gradient_ids
from .attribute import N
from .atlas import inspect, index
from .schema import Entry


def audit():
    rr = rows()
    fit = split_mask(rr)
    expected = set()
    summaries = []
    for _, s, t, n, split in design():
        summary = json.loads((episode(s, t, 0).parent / "summary.json").read_text())
        assert summary["n_action_steps"] == 10 and summary["program"] == "none"
        assert summary["suite"] == s and summary["task"] == t
        assert [r["episode"] for r in summary["episodes"]] == list(range(n))
        for r in summary["episodes"]:
            e = r["episode"]
            path = episode(s, t, e)
            with np.load(path) as d:
                assert (
                    len(d["actions"]) == r["steps"]
                    and bool(d["success"]) == r["success"]
                )
                for key in ("agentview_image", "robot0_eye_in_hand_image"):
                    assert d[key].shape == (len(d["t"]), 256, 256, 3)
            expected.add((s, t, e))
        summaries.append(summary)
    assert (
        len(rr) == 2400
        and {(r["suite"], r["task"], r["episode"]) for r in rr} == expected
    )
    assert len({(r["suite"], r["task"], r["episode"], r["chunk"]) for r in rr}) == 2400
    assert all(
        r["id"] == i and r["instruction"] != r["other"] for i, r in enumerate(rr)
    )
    families = {
        split: {(r["base"], r["task"]) for r in rr if r["split"] == split}
        for split in ("train", "test")
    }
    assert not families["train"] & families["test"] and len(families["test"]) == 8
    results = dict(
        episodes=len(expected),
        summaries=len(summaries),
        selected=len(rr),
        fit=int(fit.sum()),
        phase_counts=Counter(r["phase"] for r in rr),
    )
    expected_grad = gradient_ids(rr)
    assert len(set(expected_grad)) == 256 and fit[expected_grad].all()
    for name, ids, count in [
        ("act", list(range(len(rr))), 50),
        ("grad", expected_grad, 16),
    ]:
        files = sorted((ROOT / name).glob("*.npz"))
        assert len(files) == count
        all_ids = []
        for file in files:
            with np.load(file) as d:
                all_ids.extend(d["ids"].tolist())
                if name == "act":
                    assert d["post"].shape == (48, N) and d["other_lang"].shape == (
                        48,
                        40960,
                    )
                else:
                    assert d["contribution"].shape == (16, N, 8) and d[
                        "jacobian"
                    ].shape == (16, N, 8)
                    assert d["head"].shape == (16, 480, 8)
                    err = float(abs(d["mass"].sum(-1) - 1).max())
                    results["max_mass_error"] = max(
                        results.get("max_mass_error", 0), err
                    )
                    rel = float(
                        np.linalg.norm(d["segment"].sum(-2) - d["head"])
                        / np.linalg.norm(d["head"])
                    )
                    results["max_segment_rel"] = max(
                        results.get("max_segment_rel", 0), rel
                    )
                    assert err < 0.01 and rel < 0.02
                    assert not d["contribution"][:, 38400:40960].any()
        assert all_ids == ids
    with np.load(ROOT / "neurons.npz") as d:
        assert d["mean"].shape == (N, 3) and fit[d["top_id"]].all()
        assert (np.diff(d["top_value"], axis=0) <= 0).all()
        assert (d["rms"] + 1e-5 >= abs(d["mean"])).all()
    for key in ("weights", "neurons", "directions", "writers", "chunks"):
        with np.load(ROOT / (key + ".npz")) as d:
            for name in d.files:
                val = d[name]
                if val.dtype.kind == "f":
                    assert np.isfinite(val).all(), (key, name)
    with np.load(ROOT / "readers.npz") as d:
        assert d["auc"].shape[1] == N and d["r2"].shape == (6, N)
        for name in d.files:
            if "auc" in name:
                assert np.nanmin(d[name]) >= -1e-6 and np.nanmax(d[name]) <= 1.000001
    for p in PHASES:
        with np.load(ROOT / "checks" / (p + ".npz")) as d:
            assert all(
                rr[i]["split"] == "test" and rr[i]["phase"] == p for i in d["ids"]
            )
            assert all(np.isfinite(d[k]).all() for k in d.files)
    with np.load(ROOT / "writers.npz") as d:
        assert d["kv_head_mean"].shape == (5, 160, 8)
        assert d["all_segment_mean"].shape == (480, 5, 8)
    with np.load(ROOT / "checks" / "readers.npz") as d:
        assert d["delta"].shape == d["random_delta"].shape == (15, 32, 8)
        assert all(rr[i]["split"] == "test" for i in d["ids"])
        assert all(np.isfinite(d[k]).all() for k in ("delta", "random_delta", "base"))
    with np.load(ROOT / "roles.npz") as d:
        assert d["head_source"].shape == (5, 480, 5) and d["kv_effect"].shape == (
            5,
            160,
            8,
        )
    assert len(list((ROOT / "m2").glob("*.pt"))) == 6
    for f in (ROOT / "m2").glob("*.pt"):
        e = Entry.load(f.with_suffix(".json"))
        assert (
            e.base == json.loads((ROOT / "pilot.json").read_text())["base"]
            and Path(e.payload) == f
        )
    assert (
        inspect("expert", 0, 1615)["writer"].shape == (8,)
        and index("expert", 15, 2047) == N - 1
    )
    results["data_bytes_at_audit"] = sum(
        p.stat().st_size for p in ROOT.rglob("*") if p.is_file()
    )
    assert results["data_bytes_at_audit"] < 15_000_000_000
    assert not list(ROOT.rglob("*.part"))
    print(results)
    (ROOT / "audit.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    audit()
