#!/usr/bin/env python3
"""Evaluate a program (or none) on a LIBERO-Plus FAMILY: one episode (initial state 0) per variant, the model loaded once.
Needs STEER_BENCH=plus. Families: camera, robot, language, light, background, noise, layout (steer/plus.py).

  STEER_BENCH=plus .venv/bin/python scripts/run_family.py --program P.py --suite plus_libero_spatial --family camera --dev 20
  (--dev N: N random development variants, seeded by --seed; --variants 3,17,40: chosen development variants)

Held-out variants (outputs/plus/splits.json) are refused here; scripts/verify.py runs them. Writes
outputs/programs/<program>/<suite>__<family>/summary.json.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from scripts.run_program import evaluate  # noqa: E402
from steer.hooks import Steering  # noqa: E402
from steer.introspect import Introspect  # noqa: E402
from steer.library import load_direction, load_program  # noqa: E402
from steer.plus import splits  # noqa: E402
from steer.rollout import Policy, load_task  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--program", required=True)
    p.add_argument("--suite", required=True)
    p.add_argument("--family", required=True)
    p.add_argument("--dev", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--variants", default="")
    p.add_argument("--heldout", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--n-action-steps", type=int)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    fam = splits()[a.suite][a.family]
    if a.heldout:
        ids = fam["heldout"]
    elif a.variants:
        ids = [int(x) for x in a.variants.split(",")]
        bad = [i for i in ids if i not in fam["dev"]]
        if bad:
            raise SystemExit(f"not development variants of {a.suite} {a.family}: {bad}")
    else:
        ids = sorted(random.Random(a.seed).sample(fam["dev"], min(a.dev or 20, len(fam["dev"]))))
    module = None if a.program == "none" else load_program(a.program)
    name = "none" if module is None else Path(a.program).stem
    out = a.out or HERE / "outputs" / "programs" / name / f"{a.suite}__{a.family}"
    out.mkdir(parents=True, exist_ok=True)
    n_steps = a.n_action_steps or getattr(module, "N_ACTION_STEPS", None)
    policy = Policy(n_action_steps=n_steps)
    steering = Steering(policy)
    dirs = {}
    for d in getattr(module, "DIRECTIONS", []) if module else []:
        data = load_direction(d)
        for layer in range(data["unit"].shape[0]):
            dirs[f"{d}@{layer}"] = (data["where"], layer, data["unit"][layer])
    intro = None if os.environ.get("STEER_EXTERNAL") == "1" else Introspect(policy, directions=dirs)
    runs = []
    for i in ids:
        vdir = out / f"v{i}" if a.trace else None
        if vdir is not None:
            vdir.mkdir(parents=True, exist_ok=True)
        r = evaluate(policy, steering, intro, load_task(a.suite, i), [0], module, a.trace, vdir)
        e = r["episodes"][0]
        e["variant"] = i
        runs.append(e)
        print(f"  variant {i}: {'success' if e['success'] else 'fail'}", flush=True)
    res = {"success_rate": sum(e["success"] for e in runs) / len(runs), "episodes": runs, "program": name, "suite": a.suite,
           "family": a.family, "n_action_steps": n_steps}
    (out / ("summary_heldout.json" if a.heldout else "summary.json")).write_text(json.dumps(res, indent=1) + "\n")
    print(f"{name} on {a.suite} {a.family}: success {res['success_rate']:.2f} over {len(runs)} variants")


if __name__ == "__main__":
    main()
