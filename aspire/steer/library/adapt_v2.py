"""THE LIBRARY'S ADAPTATION PROCEDURE (meta-learning inner loop), v2 (session 5): RETRIEVE -> SCREEN -> DISTIL -> STORE.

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

Procedure (JOURNAL session 5, E90-E97):
 1. Episode 0 runs the normalised instruction (observations saved) -> scene key of the first frame (steerlib/skills.py).
 2. Candidates (steerlib/skills.candidates): trained skills of the same scene ranked by how much of the new goal they contain
    (a trained composite whose execution passes through the new goal state succeeds as soon as that state occurs, E91), pairs
    of in-scene skills run in sequence (steerlib/seqprog), the EXPERIENCE STORE (tasks adapted before: their winning plans and
    their LEARNED ADAPTERS, retrieved by scene key + instruction overlap), and the instruction itself.
 3. Successive halving with multiplexed runs (one simulator process screens several candidates): 5 x 2, then 2 x 3 episodes.
 4. DISTIL (E96): the best plan's successful episodes -> LoRA adapter RELABELLED with the new instruction (library/tools/
    distil.py, ~1 min). The VLA then executes the NEW instruction itself (no retrieval needed at test time). The last episodes
    check it; the program is the learned skill (instruction + adapter) unless it does clearly worse than the plan.
 5. STORE: the result, plan and adapter go to library/skills/experience.jsonl and library/adapters/learned/, so later tasks in the
    same scene can retrieve them (the library grows with every adapted task).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

LIB = Path(__file__).resolve().parent
sys.path.insert(0, str(LIB))
from steerlib import seqprog, skills  # noqa: E402

EXPERIENCE = LIB / "skills" / "experience.jsonl"
LEARNED = LIB / "adapters" / "learned"
PY = str(LIB.parent / ".venv" / "bin" / "python")
STORE = True              # append results to the experience store (scripts/adapt.py runs on meta-train)
DISTIL = True
SEC_PER_EP = 30           # failing 400-step episode with 10-step replanning ~25 s; +20 s per simulator process
LIMIT_SEC = 13.5 * 60     # scripts/adapt.py stops adaptation runs after 15 min
DISTIL_SEC = 100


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


def _safe_run(env, prog, eps, t0, save_obs=True, reserve=0):
    """env.run unless it would overrun the wall clock (then fewer episodes, or None)."""
    left = LIMIT_SEC - reserve - (time.time() - t0) - 20
    n = min(len(eps), int(left // SEC_PER_EP))
    if n < 1:
        env.log("skipping run: wall clock")
        return None
    try:
        return env.run(prog, eps[:n], save_obs=save_obs)
    except (TimeoutError, RuntimeError) as err:
        env.log(f"run failed: {err}")
        return None


def _pk(plan, ad=None):
    return json.dumps([plan, ad])


def adapt(env):
    t0 = time.time()
    instr = env.instruction
    index = skills.SkillIndex()
    work = Path(env.workdir)
    tally, wins = {}, {}                                   # plan key -> [successes, trials]; plan key -> success npz files

    def run(name, arms, eps, reserve=0):
        """arms: list of (plan, adapter or None); episode i of the run -> arm i mod len(arms)."""
        plans, ads = [a[0] for a in arms], [a[1] for a in arms]
        prog = seqprog.write_mux(work / f"{name}.py", plans, ads if any(ads) else None)
        res = _safe_run(env, prog, eps, t0, reserve=reserve)
        if res is None:
            return None
        for i, e in enumerate(res["episodes"]):
            k = _pk(*arms[i % len(arms)])
            t = tally.setdefault(k, [0, 0])
            t[0] += int(e["success"]); t[1] += 1
            if e["success"]:
                wins.setdefault(k, []).append(str(env.last_dir / f"episode_{e['episode']}.npz"))
        return res

    def rate(k):
        s, n = tally.get(k, [0, 0])
        return s / max(n, 1)

    # 1. one episode of the instruction itself -> scene key
    orig = [skills.normalise(instr)]
    res = run("screen0", [(orig, None)], [0])
    key = _first_key(env.last_dir, 0) if res is not None else None
    cands = skills.candidates(instr, key, index, k=5, extra=_load_experience(instr, key))
    prior = {}
    for c in cands:
        ad = (c.get("adapters") or [None])[0]
        prior[_pk(c["plan"], ad)] = c["score"]
        env.log(f"cand {c['score']:.2f} {c['plan']} ad={ad} ({c['why']})")
    if key is not None:
        sims = index.scene_sim(key)
        env.log(f"scene: nearest trained {index.name[int(np.argmax(sims))]} sim {sims.max():.2f}")

    # 2. successive halving: 5 x 2, then 2 x 3
    arms = [(c["plan"], (c.get("adapters") or [None])[0]) for c in cands if c["plan"] != orig or (c.get("adapters") or [None])[0]][:5] or [(orig, None)]
    next_ep = 1
    for r, (n, per) in enumerate([(5, 2), (2, 3)]):
        arms = arms[:n]
        eps = list(range(next_ep, min(next_ep + len(arms) * per, 20)))
        if not eps or len(eps) > env.budget or run(f"screen{r + 1}", arms, eps, reserve=DISTIL_SEC) is None:
            break
        next_ep = eps[-1] + 1
        order = sorted(tally, key=lambda k: (-rate(k), -tally[k][0], -prior.get(k, 0)))
        arms = [tuple(json.loads(k)) for k in order]
        env.log(f"round {r + 1}: " + "; ".join(f"{k} {tally[k][0]}/{tally[k][1]}" for k in order))
    best_plan, best_ad = arms[0]
    bk = _pk(best_plan, best_ad)
    program, chosen = None, bk

    # 3. distil the best plan's successes into an adapter for the NEW instruction, check it on the remaining episodes
    files = wins.get(bk, [])
    adapter = None
    if DISTIL and files and time.time() - t0 < LIMIT_SEC - DISTIL_SEC - 60:
        slug = hashlib.md5((instr + str(key.round(2).tolist() if key is not None else "")).encode()).hexdigest()[:10]
        out = LEARNED / f"{'_'.join(skills.words(instr))[:40]}_{slug}"
        try:
            LEARNED.mkdir(parents=True, exist_ok=True)
            r = subprocess.run([PY, str(LIB / "tools" / "distil.py"), "--out", str(out), "--instr", orig[0], *files],
                               cwd=LIB.parent, capture_output=True, text=True, timeout=DISTIL_SEC + 60)
            if r.returncode == 0:
                adapter = str(out)
                env.log(f"distilled {len(files)} successes -> {adapter}")
            else:
                env.log(f"distil failed: {r.stderr[-300:]}")
        except (OSError, subprocess.TimeoutExpired) as err:
            env.log(f"distil failed: {err}")
    if adapter is not None and next_ep < 20 and env.budget > 0:
        eps = list(range(next_ep, min(20, next_ep + env.budget)))
        res = run("check_learned", [(orig, adapter)], eps)
        lk = _pk(orig, adapter)
        if res is not None:
            env.log(f"learned skill {tally[lk][0]}/{tally[lk][1]} vs plan {tally[bk][0]}/{tally[bk][1]}")
            if tally[lk][0] >= max(1, round(rate(bk) * tally[lk][1]) - 1):
                chosen = lk
    elif next_ep < 20 and env.budget > 0:
        run("screen_final", [(best_plan, best_ad)], list(range(next_ep, min(20, next_ep + env.budget))))
    s, n = tally.get(bk, [0, 0])
    env.log(f"best plan {best_plan} ad={best_ad}: {s}/{n}; chosen {chosen}; tally " + json.dumps(tally))
    if STORE and key is not None:
        try:
            with EXPERIENCE.open("a") as f:
                f.write(json.dumps({"instr": instr, "plan": best_plan, "plan_adapter": best_ad, "successes": s, "trials": n,
                                    "adapter": adapter, "learned": tally.get(_pk(orig, adapter)) if adapter else None,
                                    "key": key.round(5).tolist(), "tally": tally, "wins": wins.get(bk, [])}) + "\n")
        except OSError as err:                              # read-only library copy (operator evaluation)
            env.log(f"experience store not written: {err}")
    plan, ad = json.loads(chosen)
    if tally.get(chosen, [0, 0])[0] == 0:
        return "none"
    return seqprog.write_program(work / "adapted.py", plan, adapters=ad, description=f"skill plan {plan} adapter {ad}")
