#!/usr/bin/env python3
"""Meta-learning inner loop: adapt the frozen VLA to a NEW task with a fixed episode budget, then evaluate.

  .venv/bin/python scripts/adapt.py --entry library/adapt.py --tag lib_v150 --tasks libero_90:3 libero_goal_task:0
  .venv/bin/python scripts/adapt.py --entry library/adapt.py --tag lib_v150 --split meta_train --limit 10
  .venv/bin/python scripts/adapt.py --entry frozen --tag frozen --split meta_test --operator      # operator only

The entry is a Python file defining `adapt(env) -> str` (the path of the program to evaluate), or one of the built-in
baselines: `frozen` (no adaptation) and `selfimit` (run the frozen VLA on the budget, train a LoRA adapter on its own
successes; no steering). The entry sees only:
  env.instruction            the task's instruction (no suite, task id or task name; programs run blind too)
  env.budget                 episodes left (each simulator episode on initial states 0-19 costs one)
  env.run(program, episodes, save_obs=False, trace=False) -> summary dict (per-episode success, steps) and env.last_dir,
                             the folder with that run's traces / episode_<n>.npz observations
  env.workdir                a private folder for adapters, edits and generated programs
  env.log(msg)               appended to <workdir>/log.txt
Offline work (lab forward passes, LoRA training) is free but limited by --minutes of wall clock.

Evaluation: the returned program runs blind on initial states --eval (default 20-29 for meta-train, 20-49 for meta-test)
against the frozen VLA with the same replanning interval; results go to outputs/adapt/<tag>/<suite>__<task>.json and a line
in outputs/adapt/RESULTS.md. Meta-test tasks (outputs/meta/split.json) are refused without --operator.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PY = str(HERE / ".venv" / "bin" / "python")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "scripts"))
from verify import frozen_program, replan_steps  # noqa: E402

OUT = HERE / "outputs" / "adapt"
DEV = range(0, 20)


class BudgetExceeded(RuntimeError):
    pass


class Env:
    def __init__(self, suite: str, task: int, instruction: str, budget: int, workdir: Path, deadline: float):
        self._suite, self._task = suite, task
        self.instruction, self.budget, self.workdir, self._deadline = instruction, budget, workdir, deadline
        self.last_dir: Path | None = None
        self._k = 0
        workdir.mkdir(parents=True, exist_ok=True)

    def log(self, msg) -> None:
        with (self.workdir / "log.txt").open("a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")

    def run(self, program: str, episodes, save_obs: bool = False, trace: bool = False) -> dict:
        eps = list(episodes)
        if any(e not in DEV for e in eps):
            raise ValueError("adaptation episodes must be initial states 0-19")
        if len(eps) > self.budget:
            raise BudgetExceeded(f"{len(eps)} episodes requested, {self.budget} left")
        if time.time() > self._deadline:
            raise TimeoutError("adaptation wall-clock limit reached")
        self.budget -= len(eps)
        self._k += 1
        out = self.workdir / f"run{self._k:02d}"
        cmd = [PY, "scripts/run_program.py", "--program", str(program), "--suite", self._suite, "--task", str(self._task),
               "--episodes", ",".join(map(str, eps)), "--out", str(out), "--blind"]
        cmd += ["--save-obs"] if save_obs else []
        cmd += ["--trace"] if trace else []
        r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
        if r.returncode != 0:
            self.log(f"run failed: {r.stderr[-400:]}")
            raise RuntimeError(r.stderr[-400:])
        self.last_dir = out
        res = json.loads((out / "summary.json").read_text())
        self.log(f"run{self._k:02d} {Path(str(program)).name} eps {eps}: success {res['success_rate']:.2f}; budget left {self.budget}")
        return res


def builtin(name: str):
    """Baseline entries."""
    if name == "frozen":
        return lambda env: "none"
    if name == "selfimit":
        def selfimit(env):                               # plain self-imitation: frozen rollouts -> LoRA on own successes
            res = env.run("none", range(env.budget), save_obs=True)
            wins = [e["episode"] for e in res["episodes"] if e["success"]]
            env.log(f"selfimit: {len(wins)} own successes")
            if not wins:
                return "none"
            src = HERE / "scripts" / "baselines" / "selfimit_train.py"
            r = subprocess.run([PY, str(src), "--obs", str(env.last_dir), "--episodes", ",".join(map(str, wins)),
                                "--out", str(env.workdir / "adapter")], cwd=HERE, capture_output=True, text=True)
            if r.returncode != 0:
                env.log(f"selfimit training failed: {r.stderr[-300:]}")
                return "none"
            prog = env.workdir / "selfimit_program.py"
            prog.write_text((HERE / "scripts" / "baselines" / "selfimit_program.py").read_text()
                            .replace("ADAPTER_PATH", str(env.workdir / "adapter")))
            return str(prog)
        return selfimit
    raise SystemExit(f"unknown built-in entry {name}")


def load_entry(path: str):
    if path in ("frozen", "selfimit"):
        return builtin(path)
    spec = importlib.util.spec_from_file_location("adapt_entry", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.adapt


def heldout(program: str, suite: str, task: int, eval_eps: str, out: Path) -> dict:
    f = out / "summary_heldout.json"
    if not f.exists():
        subprocess.run([PY, "scripts/run_program.py", "--program", program, "--suite", suite, "--task", str(task),
                        "--episodes", eval_eps, "--heldout", "--blind", "--out", str(out)], cwd=HERE, check=True,
                       capture_output=True)
    return json.loads(f.read_text())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entry", required=True, help="adapt-module path, or frozen | selfimit")
    p.add_argument("--tag", required=True, help="name of this run (outputs/adapt/<tag>/)")
    p.add_argument("--tasks", nargs="*", default=[], help="suite:task pairs")
    p.add_argument("--split", choices=["meta_train", "meta_test"])
    p.add_argument("--limit", type=int, help="first n tasks of the split")
    p.add_argument("--budget", type=int, default=20)
    p.add_argument("--minutes", type=float, default=15, help="wall-clock limit per task for the adaptation")
    p.add_argument("--eval", help="held-out initial states (default 20-29 meta-train, 20-49 meta-test)")
    p.add_argument("--operator", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    split = json.loads((HERE / "outputs" / "meta" / "split.json").read_text())
    test = {(t["suite"], t["task"]) for t in split["meta_test"]}
    todo = [(s, int(t)) for s, t in (x.split(":") for x in a.tasks)]
    if a.split:
        todo += [(t["suite"], t["task"]) for t in split[a.split]][: a.limit]
    if any(t in test for t in todo) and not a.operator:
        raise SystemExit("meta-test tasks are reserved for the operator's final evaluation")
    adapt = load_entry(a.entry)
    run_dir = OUT / a.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    from steer.rollout import load_task
    for suite, task in todo:
        rec = run_dir / f"{suite}__{task}.json"
        if rec.exists():
            continue
        eval_eps = a.eval or ("20-49" if (suite, task) in test else "20-29")
        work = run_dir / f"{suite}__{task}"
        env = Env(suite, task, load_task(suite, task).instruction, a.budget, work, time.time() + 60 * a.minutes)
        t0 = time.time()
        try:
            program = adapt(env) or "none"
            error = None
        except Exception as e:                           # a failed adaptation scores as the frozen policy
            program, error = "none", f"{type(e).__name__}: {e}"
            env.log(f"adaptation failed: {error}")
        spent = a.budget - env.budget
        prog = heldout(program, suite, task, eval_eps, work / "eval")
        n = None if program == "none" else replan_steps(program, None)
        base_prog = frozen_program(n)
        base_dir = HERE / "outputs" / "adapt" / "_frozen" / f"{Path(base_prog).stem}" / f"{suite}__{task}__{eval_eps}"
        base = heldout(base_prog, suite, task, eval_eps, base_dir)
        k_p = sum(e["success"] for e in prog["episodes"]); k_b = sum(e["success"] for e in base["episodes"])
        n_e = len(prog["episodes"])
        out = {"suite": suite, "task": task, "instruction": env.instruction, "entry": a.entry, "program": program,
               "episodes_spent": spent, "adapt_minutes": round((time.time() - t0) / 60, 1), "eval": eval_eps,
               "frozen": f"{k_b}/{n_e}", "adapted": f"{k_p}/{n_e}", "error": error}
        rec.write_text(json.dumps(out, indent=1) + "\n")
        line = f"| {a.tag} | {suite} {task} | {spent} | {k_b}/{n_e} | {k_p}/{n_e} | {out['adapt_minutes']} | {error or ''} |"
        res = OUT / "RESULTS.md"
        if not res.exists():
            res.write_text("| tag | task | episodes spent | frozen | adapted | minutes | error |\n|---|---|---|---|---|---|---|\n")
        with res.open("a") as f:
            f.write(line + "\n")
        print(line, flush=True)


if __name__ == "__main__":
    main()
