WEIGHTS-ONLY RUN (from the operator). This replaces MISSION's targets, the TARGETS and RESERVED paragraphs, "at most 2 simulator jobs"
and "work until the driver stops you".
BENCHMARK: LIBERO-PRO. `source env.sh` first, from this folder.
YOUR DELIVERABLE IS A NEW SmolVLA, NOT A PROGRAM: a weights checkpoint (library/weights/apply.py documents the format: deltas added to
existing parameters, and/or appended SwiGLU units in any MLP). It is run by library/weights/weights_program.py, which only loads it;
the VLA then runs with no hooks, no steering, no rewriting. The verification driver REFUSES anything else (any other program, a changed
apply.py). Write the checkpoint the way you like: closed-form fits, least squares, rank-one edits, directions found offline, units you
design by hand, removing a direction from output columns, compiling a rule into appended gated units.
TARGETS (unseen; the frozen VLA fails both):
 A. suite libero_10_lan, task 4: the instruction is reworded ("place white mug on left plate and yellow-white mug on right plate");
    frozen 0/30. The skill exists under the trained wording; the obstacle is how the reworded words are read.
 B. suite libero_object_swap, task 5: "pick up the tomato sauce and place it in the basket", objects moved; frozen 0/30. The motions
    exist (knob steering reached moved objects before); the obstacle is mapping where the named object is to the reach.
One checkpoint for both is best; one per target is fine. It must not break known tasks: before submitting, run it on development
episodes 0-9 of libero_object task 0 and libero_10 task 4 (trained wording) and report frozen vs edited.
METHOD: read library/weights/WSP_TRACE_PLAYBOOK.md first (how the published weight programmer worked, step by step, and its 50-pass
protocol translated to this model and these two targets). THINK LIKE A PROGRAMMER OF THIS NETWORK: find the obstacle (which tokens, heads, layers, directions carry the failure), decide what to
write and where, write it, measure it offline, then check in the simulator. Removing an obstacle is more likely to work than adding a
new ability.
FEEDBACK, cheap first: library/weights/core.py runs batched offline forward passes on saved observations (outputs/rec/n10, or save
your own with --save-obs) in seconds; apply_module(policy, path) loads a checkpoint offline and returns undo(). Use offline checks for
most iterations; use the simulator to confirm.
NO TRAINING: no gradient descent of any kind (no LoRA, no fine-tuning, no optimiser loop over weights). Closed-form solves (least
squares, pinv, SVD, rank-one), probes fitted in closed form, hand-set weights and search over a few candidate edits scored by forward
passes are allowed. No simulator ground truth (object poses, qpos, contacts, goal state, BDDL) in anything you fit or write.
EVIDENCE: for each edit, a control at the same size (wrong sign, wrong site, or random) that fails; report changed and added weights
(apply.stats) and the share of the model.
- Development: scripts/run_program.py --program <your copy of weights_program.py> --suite S --task T --episodes 0-9 [--trace] [--save-obs].
  Episodes 20-49 are held out: never run or read them.
- Verification: copy library/weights/weights_program.py to library/programs/candidates/<name>.py, change ONLY its CHECKPOINT line, and
  write library/programs/candidates/VERIFY_<suite>__<task>__<name> containing that program path. At most 3 are run in total.
BUDGET: 180 minutes from the START file; `./timeleft.sh` shows what is left. At the end write DONE.md: per target the checkpoint, its
held-out result, what it changes (which parameters, how many weights, share), the obstacle you found and the evidence, the control
result, the known-task check, and what failed.
- library/notes/JOURNAL.md as you go: time, hypothesis, what would refute it, result.
Work ONLY inside this folder (exceptions: .venv and the model caches and datasets the harness loads). Do not edit steer/ or scripts/. No git.
No sub-agents. Do not list the machine's processes. ONE model in memory at a time, and only when `free -g` shows at least 12 GB
available: other runs share this machine. Never touch processes you did not start.
