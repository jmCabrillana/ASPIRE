SESSION 5 FOCUS (from the operator): META-LEARNING ON NEW TASKS. This replaces the earlier targets (paraphrases and swaps are
done; their entries stay in the library as tools). The question now: can the library make the frozen VLA LEARN NEW TASKS, and
learn them faster as the library grows, i.e. a meta-learning framework built from steering, edits and adapters that truly
augments the base VLA?
- NEW TASKS: LIBERO-PRO *_task suites (libero_goal_task, libero_spatial_task, libero_object_task, libero_10_task: new goals in the
  trained scenes, e.g. "Turn off the stove", "Push the cream cheese to the front of the stove", "Put the wine bottle on the plate";
  the instruction is the task's real one) and LIBERO-90 (90 tasks, many in scenes the VLA was not fine-tuned on). Frozen
  baselines (10 episodes each): outputs/baseline/<suite>__<task>.json. Split: outputs/meta/split.json (meta_train / meta_test).
META-TEST (held out: never record, run, look at or adapt on these; evaluated only by the operator at the end):
- libero_90 scenes: KITCHEN_SCENE2, KITCHEN_SCENE5, KITCHEN_SCENE8, LIVING_ROOM_SCENE2, LIVING_ROOM_SCENE5, STUDY_SCENE2 (every libero_90 task in these scenes)
- libero_goal_task 2, libero_goal_task 3, libero_goal_task 5, libero_goal_task 6, libero_goal_task 7, libero_goal_task 8, libero_spatial_task 1, libero_spatial_task 3, libero_spatial_task 5, libero_spatial_task 6, libero_spatial_task 7, libero_spatial_task 8, libero_spatial_task 9, libero_object_task 0, libero_object_task 3, libero_object_task 7, libero_10_task 0, libero_10_task 3, libero_10_task 4, libero_10_task 7, libero_10_task 9
- THE DELIVERABLE is library/adapt.py: adapt(env) -> program, the procedure that adapts the frozen VLA to a new task with 20
  simulator episodes (read its docstring and scripts/adapt.py). It sees only the instruction and the outcomes of the episodes it
  runs (programs run blind: no suite, task id or task name). Measure it on meta-train tasks with
    .venv/bin/python scripts/adapt.py --entry library/adapt.py --tag <name> --tasks libero_90:3 libero_goal_task:0 ...
  (held-out initial states 20-29 of meta-train tasks are fine for this outer loop) and compare with the built-in baselines
  --entry frozen and --entry selfimit (frozen rollouts -> LoRA on its own successes, no steering); results in
  outputs/adapt/RESULTS.md. The operator will run the final evaluation on meta-test (20-49) with a frozen copy of the library.
- WHAT WOULD BE A DISCOVERY: ways to get FIRST successes on skills the VLA lacks (most new tasks will start at 0): composing
  trained sub-skills (sequencing instructions the VLA knows, e.g. "open the drawer" then "put the bowl in the drawer"),
  retargeting known motions with the knobs, transferring adapters between related tasks, steering vectors or edits that
  generalise across tasks (object identity, verb, destination), activation-keyed retrieval of what worked before; then making the
  procedure itself improve with experience: store per-task results (keys, adapters, edits, what worked) so later tasks start
  higher (zero-shot rises with library size) and adapt in fewer episodes. Look for mechanisms, not only scores: why a
  composition works, what an adapter trained on task A changes on task B, which internal signals predict that a skill will
  transfer.
- Report sample efficiency (episodes, successes, minutes) for everything. Keep one simulator job at a time. The paraphrase/swap
  rules still hold (no simulator internals in programs, frozen weights checked, no git, never push).

SESSION 4 FOCUS (from the operator). Read the SESSION 3 block of library/notes/SUMMARY.md and knowledge/action_expert.md first,
then the end of JOURNAL.md. Session 3 turned swapped layouts into an internal pipeline (knob controller -> self-distilled adapter
-> AdapterBank) and found that every internal lever breaks beyond ~15-20 cm of memorised behaviour. This session:
- BEYOND THE CAPTURE RADIUS: spatial_swap 1/3/6/8 and goal_swap are still ~0. Find why grasp-keeping, lifting and descent break
  far from memory (internal cause, not just the symptom) and an internal fix: chained adapters (each step re-memorises a nearer
  point, curriculum over shift size), a state/proprio reframe learned inside the network, or knobs on the executed steps.
- ONE GENERAL ENTRY instead of one adapter per task: an adapter, edit or bank that handles several swapped layouts from the image
  (no task id), so it can be reused on unseen tasks; replace the task-id adapter lookup (compose_lan_swap, auto.py) with
  retrieval. Measure what transfers to a layout it never saw.
- TRAINING-FREE EDITS: improve the closed-form L11 edit (more states, low rank, iterated fit) towards the trained adapters.
- UNSOLVED LANGUAGE: goal_lan 3 and 5 with internal entries.
- VERIFY the strongest entries on held-out states. Same rules: reserved suites untouched, one simulator job at a time.

SESSION 3 FOCUS (from the operator). Read library/notes/SUMMARY.md (both session blocks), the end of JOURNAL.md,
knowledge/network_map.md, knowledge/discoveries.md, steerlib/README.md and INDEX.md first. Session 2 found a linear,
task-independent planar motion code at action-expert layer 0 with a closed-form interface (Jacobian pseudo-inverse) and the first
verified internal swap controller (dest_swap_fb, spatial_swap 2: 0/30 -> 9/30). This session aims at MORE COMPLEX discoveries:
- STEERING x ADAPTER COMBINATIONS: adapters and internal levers working together, e.g. an adapter that makes the policy reliably
  release on target while the destination interface steers where; adapters trained on self-generated steered successes (distil
  the closed-loop controller into an adapter), then compared with and combined with the lever; AdapterBank switching by phase or
  by internal signals; composite (Frankenstein) models that bundle edits, transplants and adapters; measure additivity and
  interference of each pair.
- THE RELEASE BOTTLENECK: the VLA hovers 1-4 cm from the target without letting go (every swap program). Find the internal
  cause (what in the wrist image or the state blocks the release decision) and an internal fix (lever, edit, adapter, or the
  gripper neuron gated on a learned probe).
- GRASP RETARGETING: the planar code also serves reach (cos 0.87); use it to retarget the pick of moved objects (goal_swap, the
  remaining spatial_swap tasks), giving a full internal swap controller (pick and place).
- STRUCTURE OF THE MOTION CODE: what else lives at expert L0-L8 (height, orientation, speed, gripper timing): Jacobians of other
  chunk features, their rank and consistency; a small set of closed-form knobs covering the whole action.
- VERIFY the strongest entries on held-out states, and score library versions on the development panel for the learning curve.
Keep the paper targets and discovery methods below, the reserved suites untouched, and one simulator job at a time.

SESSION 2 FOCUS (earlier, still relevant). Start from the current library (read library/notes/SUMMARY.md, JOURNAL.md, knowledge/,
steerlib/README.md, INDEX.md first). Session 1 found working text rewrites, layer-1 lexical edits and hybrid hand-backs. This
session should go beyond them, toward smarter internal interventions found by real search:
- COMBINATIONS: compose interventions (lexical edit + neuron group + adapter + steering vector + state frame) and measure whether
  they add up, interfere or unlock tasks none solves alone (goal_lan 3 and 5, goal_swap, spatial_swap 1/3/6/8, spatial_lan 0).
- GROUPS AND CIRCUITS: neuron groups (steer/interp.py clusters, interaction/synergy, downstream connections), edits of a whole
  circuit rather than one neuron; group-level levers for the target position, the object identity and the phase.
- MULTIPLE ADAPTERS: several small adapters (per skill, per phase, per object) in an AdapterBank (steer/lora.py), switched per
  chunk by activation-keyed retrieval; distil verified programs into adapters; compare against a single adapter.
- ADVANCED SEARCH: do not hand-tune one knob at a time. Use search over intervention programs: evolutionary or population search
  over (sites, layers, groups, doses, gates), Bayesian optimisation or CMA-ES over a few continuous parameters, beam search over
  compositions, and gradient-based search inside the frozen VLA: steer/lab.py optimize_vector finds an additive vector at a layer
  (optionally on a token span) whose predicted chunks match target chunks (e.g. chunks from successful or rewritten rollouts) in
  seconds, offline. Learned vectors, groups and edits are library entries too. Screen in the offline lab, confirm in the simulator.
- Insertions inside the network: the expert reads (token, position) pairs; inserting tokens into padding slots with assigned
  positions may fix structural paraphrases without rewriting the text.
Keep writing JOURNAL.md, keep the network map and recipes up to date, and keep the reserved suites untouched.

PAPER TARGETS (what the results must eventually show; design experiments so each has clean evidence):
1. Discovered, not predefined: interventions the agent found from simulation and dissection (log how each was found: experiment,
   data, cost), compared with the seed library's predefined tools alone.
2. State-dependent control: programs that decide WHEN (phase, internal signals), WHERE (layer, tokens, neurons, adapter) and HOW
   STRONGLY to intervene from the state; show with ablations that the gating matters (always-on vs gated, fixed vs adaptive dose).
3. Composition on unseen tasks: library entries combined on task compositions never seen during development (multi-step tasks,
   new pairings of objects and destinations); the reserved suites will be the final test, so prepare general entries.
4. Improvement over time without fine-tuning: keep a fixed panel of development tasks and record, per library version, how the
   entry program (programs/candidates/auto.py) does on it, so the curve "library version -> success" can be drawn.

DISCOVERY METHODS (the method of discovery may be the main contribution; unconventional ideas are welcome, e.g.):
- Minimal sufficient intervention: optimise the smallest (sparse, L1) set of neurons or the lowest-rank change that turns a failing
  chunk into a successful one (optimize_vector + sparsity); the support of the solution IS the discovered lever.
- Control view: treat the residual stream as a control input; estimate the Jacobian d(action chunk)/d(activation) per layer and its
  top singular vectors = the directions the policy is most sensitive to (a steering basis); closed-loop controllers on internal
  state estimated by probes (feedback, not open-loop pushes).
- Model diffing: compare the fine-tuned VLM with base SmolVLM2 (which still knows English) to locate what fine-tuning changed, and
  transplant base-model representations or weights where needed (restore lost knowledge instead of re-teaching it).
- Quality-diversity / LLM-guided evolution of programs (MAP-Elites over intervention behaviours, FunSearch-style program evolution
  with the library as the genome) to find many different levers, not one.
- Features: sparse autoencoders trained on our own rollout activations to find cleaner features than neurons, then steer features.
- Automated science: generate hypotheses from failure frames and traces, test the cheapest discriminating experiment first.
