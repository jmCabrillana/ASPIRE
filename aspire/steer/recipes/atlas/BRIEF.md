ATLAS RUN (from the operator). This replaces MISSION's targets, the TARGETS and RESERVED paragraphs, "at most 2 simulator jobs"
and "work until the driver stops you".
BENCHMARK: LIBERO-PRO. `source env.sh` first, from this folder. YOUR JOB IS A MAP, NOT A SCORE.
GOAL: add verified entries to the SmolVLA atlas (library/atlas/ATLAS.md, read it first, then library/atlas/recorded.json and
library/MODES.md). An entry is a NAMED PLACE in the frozen network (e.g. "expert layer 0 MLP, neurons 1615, 402, 586, 601", "expert
layer 13 cross-attention, head 5, agentview keys", "VLM layer 2, token 'basket', value vector") plus: what it reads (what changes it),
what writing to it does to the action (gain, cross-talk on the 8 features x y z rx ry rz grip speed), how many units it uses and how
far it pushes them beyond their normal range (multiples of RMS), and the controls it passed. New kinds of edit are the most valuable:
we want edits specific to THIS model that no paper describes.
OPEN PROBLEMS, in order of value (pick, or find a better one, and say why):
 1. Sparse AND in-range: the knobs need ~900 neurons (dense), and the sparse 4-8 neuron sets need 30-570x RMS. Find small unit sets
    that move a feature within ~3-5x RMS: bound the push in the search, search across layers 0-15 jointly, try attention heads or
    the residual stream, or growing 1-6 appended gated neurons (R09/R10) as the "in-range" alternative.
 2. Gripper and rx do not separate cleanly at layer 0 (ATLAS.md section 2). Where are they cleanly writable?
 3. Readers: which few units READ task facts (object held, hand-to-target offset, phase)? Pair each reader with a writer: that pair
    is a gated circuit (WHEN x WHAT) that can be compiled into weights.
 4. Cross-attention: which heads carry where the named object is (agentview patches) and what to do with it?
FINAL TEST (after at least 3 entries): suite libero_object_swap, task 5: "pick up the tomato sauce and place it in the basket".
The frozen VLA succeeds on 0 of 30 held-out episodes: the objects are moved, it reaches the trained place. Build a repair ONLY from
atlas entries (yours or listed ones), every action the VLA's own. Report which entries it uses.
NO TRAINING: no gradient training of any kind (no LoRA, no fine-tuning, no stored trained adapter). Allowed: activation reads and
writes, hooks, attention and routing edits, closed-form weight edits, appended gated units fitted in closed form, linear probes
(least squares / logistic fits are fine), feedback controllers on activations.
INTERNAL-ONLY (enforced by STEER_INTERNAL=1): the instruction, observations and executed actions stay unchanged; every executed action
is the VLA's own output. No simulator ground truth (object poses, qpos, contacts, goal state, BDDL) in programs, tools, probes or data.
Perception from the camera images and proprioception is fine.
EVIDENCE for an entry: (a) effect beats a random unit set of the same size and push (>= 5x); (b) a failing control (wrong sign, wrong
site, or shuffled units) at the same size; (c) measured on >= 20 saved observations not used to find it; (d) a closed-loop check in
the simulator (development episodes) when it claims an effect on behaviour. Label each entry measured / closed-loop / held-out.
OUTPUT: library/atlas/new_entries.json (same fields as recorded.json plus units, push_rms, controls, n_obs, status) and a section
"## Entries from this run" appended to library/atlas/ATLAS.md, each with the command that reproduces it (tool in library/atlas/tools/).
BUDGET: 180 minutes from the START file; `./timeleft.sh` shows what is left. At the end write DONE.md: entries added (one line each),
the final-test result, what failed, and the best next open problem.
- Offline: library/atlas/measure_knobs.py and neuron_map.py show how to load the model and saved observations
  (outputs/rec/ holds saved observations; `scripts/run_program.py ... --save-obs` saves more). Offline forward passes need no simulator.
- Development: scripts/run_program.py --program P --suite libero_object_swap --task 5 --episodes 0-9 [--trace] [--save-obs].
  Episodes 20-49 are held out: never run or read them.
- Verification: write library/programs/candidates/VERIFY_libero_object_swap__5__<name> containing the program path. A driver runs the
  held-out episodes and appends to library/INDEX.md (some minutes; keep working). At most 3 are run.
- library/notes/JOURNAL.md as you go: time, hypothesis, what would refute it, result.
Work ONLY inside this folder (exceptions: .venv and the model caches and datasets the harness loads). Do not edit steer/ or scripts/. No git.
No sub-agents. Do not list the machine's processes. ONE heavy process at a time (one model in memory), and only when `free -g` shows at
least 12 GB available: other runs share this machine. Never touch processes you did not start.
