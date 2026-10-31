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
