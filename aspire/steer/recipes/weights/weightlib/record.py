"""Run scripts/run_program.py on bounded groups of missing development episodes."""

import sys
import time
import json
import argparse
import numpy as np
from .design import design, episode, ROOT


def record(group, limit):
    import torch
    from scripts import run_program as run

    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 9_600_000_000 / torch.cuda.get_device_properties(0).total_memory)
    )
    # Avoid unused attention replay and host synchronisations. No program or trace consumes them.
    run.Introspect = lambda *args, **kwargs: None
    start = time.monotonic()
    policy = run.Policy(n_action_steps=10)
    run.Policy = lambda **kwargs: policy
    orig = policy.act
    counters = [0.0, 0.0, 0]

    def timed(obs, instruction):
        due = policy.chunk_due()
        t0 = time.monotonic()
        action = orig(obs, instruction)
        counters[int(due)] += time.monotonic() - t0
        counters[2] += 1
        if counters[2] % 100 == 0:
            print(
                time.strftime("%T"),
                "steps",
                counters[2],
                "queued/plan seconds",
                counters[:2],
            )
        return action

    policy.act = timed
    for i, (base, s, t, n, split) in enumerate(design()):
        if i // 4 != group:
            continue
        todo = [e for e in range(n) if not episode(s, t, e).exists()]
        if not todo:
            continue
        if time.monotonic() - start > limit:
            break
        out = episode(s, t, 0).parent
        if (out / "summary.json").exists():
            raise RuntimeError(f"inconsistent pre-existing summary: {out}")
        seed = 71000 + i * 20 + todo[0]
        torch.manual_seed(seed)
        np.random.seed(seed)
        sys.argv = [
            "scripts/run_program.py",
            "--program",
            "none",
            "--suite",
            s,
            "--task",
            str(t),
            "--episodes",
            ",".join(map(str, todo)),
            "--save-obs",
            "--out",
            str(out),
            "--n-action-steps",
            "10",
        ]
        print(time.strftime("%T"), " ".join(sys.argv), "seed", seed)
        run.main()
        print(time.strftime("%T"), "peak", torch.cuda.max_memory_allocated())
        with (ROOT / "record.log").open("a") as f:
            print(
                json.dumps(
                    dict(
                        command=sys.argv,
                        torch_seed=seed,
                        peak=torch.cuda.max_memory_allocated(),
                    )
                ),
                file=f,
            )
    print("elapsed", time.monotonic() - start)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("group", type=int)
    a.add_argument("--limit", type=int, default=2500)
    args = a.parse_args()
    record(args.group, args.limit)
