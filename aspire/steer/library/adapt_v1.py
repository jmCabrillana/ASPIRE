"""THE LIBRARY'S ADAPTATION PROCEDURE (meta-learning inner loop), v1 (session 5): SKILL RETRIEVAL + BANDIT.

scripts/adapt.py calls adapt(env) once per NEW task and evaluates the program it returns on unseen initial states, against the
frozen VLA. env gives only:
  env.instruction            the instruction (no suite, task id or name; programs also run blind: ctx.task.suite == "unknown")
  env.budget                 simulator episodes left (initial states 0-19; default budget 20)
  env.run(program, episodes, save_obs=False, trace=False) -> summary dict ({"episodes": [{"episode", "success", ...}], ...});
                             env.last_dir is that run's folder (episode_<n>.npz observations with --save-obs, traces)
  env.workdir                a private folder for this task (adapters, edits, generated programs)
  env.log(msg)
Offline work (lab, LoRA training, closed-form edits) costs no episodes but counts against the wall-clock limit (15 min).
Return the path of a program file (it may load anything written to env.workdir or stored in the library), or "none".

Procedure (finding E90-E91, JOURNAL session 5):
 1. Episode 0 runs the normalised instruction with observations saved -> scene key of the first frame (steerlib/skills.py).
 2. Candidates (steerlib/skills.candidates): trained skills of the same scene ranked by how much of the new goal they contain
    (a trained composite whose execution passes through the new goal state succeeds as soon as that state occurs), pairs of
    in-scene skills run in sequence (steerlib/seqprog), entries of the EXPERIENCE STORE (tasks adapted before: what worked
    there, keyed by scene and instruction), and the instruction itself.
 3. Successive halving over the remaining budget with multiplexed runs (one simulator process screens several candidates).
 4. The best candidate (most successes, then prior score) becomes the program; its result is appended to the experience store
    (library/skills/experience.jsonl) so later tasks in the same scene can retrieve it.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

LIB = Path(__file__).resolve().parent
sys.path.insert(0, str(LIB))
from steerlib import seqprog, skills  # noqa: E402

EXPERIENCE = LIB / "skills" / "experience.jsonl"
STORE = True              # append results to the experience store (scripts/adapt.py runs on meta-train)


def _load_experience(instr=None, key=None):
    """Stored results with at least one success; the same task (identical instruction and scene) is left out, so a re-run of a
    task measures transfer from OTHER tasks only."""
    out = []
    if EXPERIENCE.exists():
        for line in EXPERIENCE.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                if e.get("successes", 0) > 0:
                    e["key"] = np.asarray(e["key"], dtype=np.float32)
                    if instr is not None and key is not None and e["instr"] == instr and float(e["key"] @ key) > 0.97:
                        continue
                    out.append(e)
    return out


def _first_key(run_dir: Path, ep: int):
    f = run_dir / f"episode_{ep}.npz"
    if not f.exists():
        return None
    return skills.scene_key(np.load(f)["agentview_image"][0])


SEC_PER_EP = 30            # failing 400-step episode with 10-step replanning ~25 s; +20 s per simulator process
LIMIT_SEC = 13.5 * 60      # scripts/adapt.py stops adaptation runs after 15 min


def _safe_run(env, prog, eps, t0, save_obs=False):
    """env.run unless it would overrun the wall clock (then fewer episodes, or None)."""
    left = LIMIT_SEC - (time.time() - t0) - 20
    n = min(len(eps), int(left // SEC_PER_EP))
    if n < 1:
        env.log("skipping run: wall clock")
        return None
    try:
        return env.run(prog, eps[:n], save_obs=save_obs)
    except (TimeoutError, RuntimeError) as err:
        env.log(f"run failed: {err}")
        return None


def adapt(env):
    t0 = time.time()
    instr = env.instruction
    index = skills.SkillIndex()
    work = Path(env.workdir)
    tally = {}                                            # plan tuple -> [successes, trials]

    def record(plans, res, eps):
        for i, e in enumerate(res["episodes"]):
            p = tuple(plans[i % len(plans)])
            t = tally.setdefault(p, [0, 0])
            t[0] += int(e["success"]); t[1] += 1

    # 1. one episode of the instruction itself, observations saved -> scene key
    orig = [skills.normalise(instr)]
    prog = seqprog.write_mux(work / "screen0.py", [orig])
    res = env.run(prog, [0], save_obs=True)
    record([orig], res, [0])
    key = _first_key(env.last_dir, 0)
    cands = skills.candidates(instr, key, index, k=5, extra=_load_experience(instr, key))
    prior = {tuple(c["plan"]): c["score"] for c in cands}
    for c in cands:
        env.log(f"cand {c['score']:.2f} {c['plan']} ({c['why']})")
    if key is not None:
        sims = index.scene_sim(key)
        env.log(f"scene: nearest trained {index.name[int(np.argmax(sims))]} sim {sims.max():.2f}")

    # 2. successive halving over the remaining 19 episodes: 5 cands x 2, top 2 x 3, best x rest
    next_ep = 1
    rounds = [(5, 2), (2, 3)]
    pool = [c["plan"] for c in cands if c["plan"] != orig][:5]
    if not pool:
        pool = [orig]
    for r, (n, per) in enumerate(rounds):
        plans = pool[:n]
        eps = list(range(next_ep, min(next_ep + len(plans) * per, 20)))
        if not eps or len(eps) > env.budget:
            break
        prog = seqprog.write_mux(work / f"screen{r + 1}.py", plans)
        res = _safe_run(env, prog, eps, t0)
        if res is None:
            break
        record(plans, res, eps)
        next_ep = eps[-1] + 1
        rank = sorted(tally, key=lambda p: (-tally[p][0] / max(tally[p][1], 1), -tally[p][0], -prior.get(p, 0)))
        pool = [list(p) for p in rank]
        env.log(f"round {r + 1}: " + "; ".join(f"{list(p)} {tally[p][0]}/{tally[p][1]}" for p in rank))
    best = pool[0]
    if next_ep < 20 and env.budget > 0:                   # spend the rest on the best (more evidence, data for later)
        eps = list(range(next_ep, min(20, next_ep + env.budget)))
        prog = seqprog.write_mux(work / "screen_final.py", [best])
        res = _safe_run(env, prog, eps, t0, save_obs=True)
        if res is not None:
            record([best], res, eps)
    s, n = tally.get(tuple(best), [0, 0])
    env.log(f"chosen {best}: {s}/{n}; tally " + json.dumps({" || ".join(p): v for p, v in tally.items()}))
    if STORE and key is not None:
      try:
        with EXPERIENCE.open("a") as f:
            f.write(json.dumps({"instr": instr, "plan": best, "successes": s, "trials": n, "key": key.round(5).tolist(),
                                "tally": {" || ".join(p): v for p, v in tally.items()}}) + "\n")
      except OSError as err:                              # read-only library copy (operator evaluation)
        env.log(f"experience store not written: {err}")
    if s == 0:
        return "none"
    return seqprog.write_program(work / "adapted.py", best, description=f"skill plan {best}")
