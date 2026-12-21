#!/usr/bin/env python3
"""Repairability check (recipes/MODES.md, step 0): is the knowledge there, and can a change of input reach it?
(A different start state does NOT mean unrepairable: it calls for the reachability test of MODES.md.)

  STEER_BENCH=plus .venv/bin/python scripts/repair_check.py --suite plus_libero_goal --family language [--n 12]

F = frozen success on N development variants. T = frozen success on their clean twins: same task and start state, trained
wording, trained camera and start pose. Same state = the robot starts in the same pose in both. Operator tool: it builds the clean
twins from the benchmark, prints totals only, and refuses held-out variants. Object positions are not compared (layout families).
"""
import argparse, json, os, random, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HERE))
from scripts.run_program import evaluate  # noqa: E402
from steer.hooks import Steering  # noqa: E402
from steer.introspect import Introspect  # noqa: E402
from steer.plus import splits  # noqa: E402
from steer.rollout import DUMMY_ACTION, Policy, _PLUS_CUT, benchmark, load_task, make_env  # noqa: E402

def base(n): return n[:min((n.find(c) for c in _PLUS_CUT if c in n), default=len(n))]

def start_pose(task):
    env = make_env(task); env.seed(0); env.reset(); obs = env.set_init_state(task.init_states[0])
    for _ in range(10): obs, _, _, _ = env.step(DUMMY_ACTION)
    env.close(); return np.array(obs["robot0_eef_pos"])

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", required=True); p.add_argument("--family", required=True); p.add_argument("--n", type=int, default=12)
    a = p.parse_args(); t0 = time.time()
    if not a.suite.startswith("plus_"): raise SystemExit("LIBERO-Plus families only; ask the question by hand (MODES.md)")
    names = [t.name for t in benchmark.get_benchmark_dict()[a.suite.removeprefix("plus_")](0).tasks]
    dev = [v for v in splits()[a.suite][a.family]["dev"] if not base(names[v]).endswith("_from")]      # truncated instruction
    rng = random.Random(0); rng.shuffle(dev); ids, per = [], {}
    for cap in range(1, a.n + 1):                                     # spread over tasks
        for v in dev:
            if len(ids) < a.n and v not in ids and per.get(base(names[v]), 0) < cap:
                ids.append(v); per[base(names[v])] = per.get(base(names[v]), 0) + 1
    policy = Policy(); st = Steering(policy); intro = Introspect(policy, directions={})
    run = lambda task: bool(evaluate(policy, st, intro, task, [0], None, False, None)["episodes"][0]["success"])
    def twin(b):
        lang = next(i for i, n in enumerate(names) if base(n) == b and "_language_" in n)
        view = next(i for i, n in enumerate(names) if base(n) == b and "_view_" in n)
        return replace(load_task(a.suite, lang), instruction=load_task(a.suite, view).instruction)
    twins = {b: twin(b) for b in per}
    F = [run(load_task(a.suite, v)) for v in ids]; Tb = {b: run(t) for b, t in twins.items()}; T = [Tb[base(names[v])] for v in ids]
    gap = [float(np.linalg.norm(start_pose(load_task(a.suite, v)) - start_pose(twins[base(names[v])]))) for v in ids[:5]]
    same = float(np.median(gap)) < 0.005; f, t = np.mean(F), np.mean(T)
    verdict = ("REACHABILITY TEST: the robot starts in a different state; test a short corrective movement before deciding (MODES.md)" if not same else
               "REPAIR MODE: the knowledge is there but unused" if t - f >= 0.15 else "STOP: little to gain, teacher is close to frozen")
    r = dict(suite=a.suite, family=a.family, n=len(ids), frozen=round(float(f), 2), teacher=round(float(t), 2),
             start_pose_gap_cm=round(100 * float(np.median(gap)), 2), same_state=same, verdict=verdict, seconds=round(time.time() - t0))
    out = HERE / "outputs" / "repair_check"; out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.suite}__{a.family}.json").write_text(json.dumps(r, indent=1) + "\n"); print("REPAIR_CHECK", json.dumps(r))

if __name__ == "__main__":
    main()
