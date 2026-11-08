"""THE LIBRARY'S ADAPTATION PROCEDURE (meta-learning inner loop). Seed version: no adaptation.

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

Grow this into the procedure that makes the frozen VLA learn new tasks fastest: e.g. retrieve related library entries from the
instruction and the first frames, try steering / adapter combinations to get first successes, distil them, store what was
learned back into the library for the next task.
"""


def adapt(env):
    env.log("seed procedure: no adaptation")
    return "none"
