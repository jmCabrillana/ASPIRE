#!/usr/bin/env python3
"""Frozen-VLA robustness profile on LIBERO-Plus: success per perturbation family (and difficulty level), one episode per
variant as the benchmark does. Needs STEER_BENCH=plus.

  STEER_BENCH=plus .venv/bin/python scripts/plus_profile.py --suite libero_spatial --per-family 15

Variants are drawn at random (seeded) per family; results go to outputs/plus/profile_<suite>.json (appended per variant, so an
interrupted run resumes).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from steer.rollout import Policy, benchmark, load_task, make_env, run_episode  # noqa: E402

CLASSES = HERE.parents[1] / "aspire" / "sim" / "cap" / "third_party" / "LIBERO-plus" / "libero" / "libero" / "benchmark" / \
    "task_classification.json"


def families(suite: str) -> dict[str, list[tuple[int, int]]]:
    """category -> [(registry index, difficulty level)] for one suite."""
    with contextlib.redirect_stdout(io.StringIO()):
        names = {t.name: i for i, t in enumerate(benchmark.get_benchmark_dict()[suite](0).tasks)}
    out = defaultdict(list)
    for e in json.loads(CLASSES.read_text())[suite]:
        if e["name"] in names:
            out[e["category"]].append((names[e["name"]], e["difficulty_level"]))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", required=True, help="libero_spatial | libero_object | libero_goal | libero_10")
    p.add_argument("--per-family", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = HERE / "outputs" / "plus" / f"profile_{a.suite}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(out.read_text()) if out.exists() else []
    seen = {r["task"] for r in done}
    rng = random.Random(a.seed)
    todo = []
    for cat, items in sorted(families(a.suite).items()):
        for idx, level in rng.sample(items, min(a.per_family, len(items))):
            todo.append((cat, idx, level))
    policy = Policy()
    for cat, idx, level in todo:
        if idx in seen:
            continue
        task = load_task(f"plus_{a.suite}", idx)
        env = make_env(task)
        try:
            r = run_episode(env, policy, task, 0)
        finally:
            env.close()
        done.append({"task": idx, "family": cat, "level": level, "success": bool(r["success"]), "steps": r["steps"],
                     "instruction": task.instruction})
        out.write_text(json.dumps(done, indent=0))
        print(f"{cat[:22]:22s} {idx:5d} L{level} {'OK ' if r['success'] else 'fail'}", flush=True)
    by = defaultdict(list)
    for r in done:
        by[r["family"]].append(r["success"])
    for cat, v in sorted(by.items()):
        print(f"{a.suite} {cat:24s} {sum(v):3d}/{len(v)}")


if __name__ == "__main__":
    main()
