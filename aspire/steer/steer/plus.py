"""LIBERO-Plus perturbation families (session 11): variant lists, the dev / held-out split, family names.

A FAMILY is (suite, category), e.g. plus_libero_spatial / camera = every camera-viewpoint variant of the 10 libero_spatial
tasks. Programs are written per family and verified on held-out VARIANTS of that family (one episode each, as the benchmark
does), never seen in development. Needs STEER_BENCH=plus.
"""

from __future__ import annotations

import contextlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CLASSES = HERE.parent / "sim" / "cap" / "third_party" / "LIBERO-plus" / "libero" / "libero" / "benchmark" / "task_classification.json"
SPLITS = HERE / "outputs" / "plus" / "splits.json"
SLUG = {"Camera Viewpoints": "camera", "Robot Initial States": "robot", "Language Instructions": "language",
        "Light Conditions": "light", "Background Textures": "background", "Sensor Noise": "noise", "Objects Layout": "layout"}
HELDOUT = 40                      # held-out variants per family (one episode each)


def families(suite: str) -> dict[str, list[tuple[int, int]]]:
    """slug -> [(registry index, difficulty level)] for a suite (libero_spatial, ..., or plus_libero_spatial, ...)."""
    from steer.rollout import benchmark
    suite = suite.removeprefix("plus_")
    with contextlib.redirect_stdout(io.StringIO()):
        names = {t.name: i for i, t in enumerate(benchmark.get_benchmark_dict()[suite](0).tasks)}
    out = defaultdict(list)
    for e in json.loads(CLASSES.read_text())[suite]:
        if e["name"] in names:
            out[SLUG[e["category"]]].append((names[e["name"]], e["difficulty_level"]))
    return dict(out)


def make_splits(suites=("libero_spatial", "libero_object", "libero_goal", "libero_10"), per_family_profile: int = 15,
                seed: int = 0) -> dict:
    """Held-out = HELDOUT random variants per family, disjoint from the frozen-profile sample (scripts/plus_profile.py)."""
    from steer.rollout import benchmark  # noqa: F401  (needs STEER_BENCH=plus)
    splits = {}
    for suite in suites:
        fam = families(suite)
        cat_of = {v: k for k, v in SLUG.items()}
        rng = random.Random(seed)                         # the same draw as plus_profile.py (sorted categories)
        profiled = set()
        for cat in sorted(cat_of[s] for s in fam):
            items = fam[SLUG[cat]]
            profiled |= {i for i, _ in rng.sample(items, min(per_family_profile, len(items)))}
        rng = random.Random(seed + 1)
        splits[f"plus_{suite}"] = {}
        for slug, items in sorted(fam.items()):
            ids = sorted(i for i, _ in items if i not in profiled)
            held = sorted(rng.sample(ids, min(HELDOUT, len(ids) // 2)))
            splits[f"plus_{suite}"][slug] = {"dev": sorted(set(i for i, _ in items) - set(held)), "heldout": held}
    SPLITS.parent.mkdir(parents=True, exist_ok=True)
    SPLITS.write_text(json.dumps(splits, indent=1))
    return splits


def splits() -> dict:
    return json.loads(SPLITS.read_text())


def is_heldout(suite: str, task: int) -> bool:
    if not suite.startswith("plus_") or not SPLITS.exists():
        return False
    return any(task in f["heldout"] for f in splits().get(suite, {}).values())
