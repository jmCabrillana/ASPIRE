# SESSION 6 (2026-12-07 11:37 - 19:38) WEIGHT PROGRAMMING, INTERNAL-ONLY - read this block first
(Written by the operator from JOURNAL E103-E117 and outputs/adapt/RESULTS.md; the agent stopped before writing it.)

## Held-out panel, 12 LIBERO-90 meta-train tasks (initial states 20-29, one demo, internal-only rule)
| method | data | change size | total /120 |
|---|---|---|---|
| frozen (10-step replanning) | - | - | 7 |
| demolora (baseline recipe) | 1 demo | rank-8 LoRA ~150k | 33 |
| s6_v8: replays + shuffled/batched recipe + practice | 1 demo + 12 replays + 8 practice | LoRA | **59** (wins 10/12) |
| s6_assoc1: instruction-keyed rank-one value edits, 8 odd expert v_proj (E112) | 1 demo | 2,560 numbers | 27 |
| s6_vec7: one bias vector after expert L7 (E116) | 1 demo | 720 numbers | 11 |
| s6_assocrep: association fitted on demo + replays (4 tasks) | 1 demo + 12 replays | 2,560 | 18/40 (= assoc1 on those tasks; v8 27/40) |
Per task (demolora / v8 / assoc1 / vec7): 0 10/4/9/0, 6 4/7/4/3, 9 5/6/3/0, 18 0/2/0/0, 27 0/1/0/0, 33 0/1/0/0 (frozen 2),
36 0/3/0/0, 47 2/8/1/0 (frozen 3), 57 2/8/3/3, 71 4/10/2/0, 74 6/6/5/5, 87 0/3/0/0.

## Findings
1. E110: the baseline LoRA recipe UNDERFITS beyond one episode; shuffled batches + lr 1e-3 fix it. v8's gain = better
   fine-tuning (data x recipe). Fair comparison needs demolora with the same recipe (not yet run).
2. E109: one demo replayed open-loop from other initial states succeeds often (LIBERO's start states vary little): a
   benchmark artefact used as data generation.
3. E112: a 2,560-number instruction-keyed rank-one association recovers 91% of the one-demo LoRA's gain offline and 27 vs 33
   in sim (about 80% of the gain over frozen); leaks to minimal-pair instructions (top/bottom drawer, red/white mug).
4. E112/E114: trained adapters mostly change how the expert READS THE IMAGES (wrist camera most), not the words. v8's adapter
   is massively redundant: any half (q or v, odd or even layers) or its rank-1 truncation keeps the effect; one layer does not.
5. E116: a one-demo task is partly a constant bias of the expert's middle (L7): one 720-number vector gives 62% of the
   gain offline but only 11/120 in sim; tasks 0 and 18 need a state-dependent (instruction-keyed) change.
6. Extra replayed data does not help the 2,560-number association (18/40 with or without), but helps a LoRA a lot: the
   programmed edit saturates at about one-demo fine-tuning level.
7. NEGATIVE, zero-shot: E113 predicted values (mean, ridge, kNN from the instruction key) HURT on new scenes and on new goals
   in known scenes; the values are scene-specific motion corrections, not verb or skill codes. E117 task arithmetic
   (scene x goal cells) does not beat frozen. No zero-shot weight programming yet.
8. One-demo methods damage tasks the frozen VLA partly solves (33, 47): a damage check is needed before entry.

## Next steps
- demolora with the E110 recipe (fair baseline for v8); meta-test evaluation (48 tasks) of demolora, v8, assoc1.
- Programmed edits with more capacity where needed (state-dependent keys, a few layers), keeping the size advantage.
- A damage gate: keep the frozen VLA where the edit lowers practice success.

# SESSION 5 (2026-11-08 20:20 - 11-09) META-LEARNING ON NEW TASKS - read this block first

## Deliverable: library/adapt.py (v4b) - adapt(env) -> program, 20 episodes, instruction only
retrieve trained skills of the same scene (scene key of the first frame) whose goal CONTAINS the new goal, 2-skill sequences,
stored experience, the instruction itself -> successive halving (multiplexed runs; posterior ranking with a retrieval prior)
-> program = best plan (10-step replanning); >= 5 wins are distilled into a learned-skill adapter (new wording) and stored
with the result in skills/experience.jsonl for later tasks. v4b adds COUNTERFACTUAL-LAYOUT arms in multi-layout scenes
(a trained layout's wording + its recorded frames for the first 6 chunks; 2 episodes per arm). v1-v3 kept (adapt_v1/2/3.py).

## Held-out results (meta-train tasks, initial states 20-29; frozen10 = frozen VLA with the same 10-step replanning)
| task (meta-train) | instruction | frozen10 | adapt.py | what it found |
|---|---|---|---|---|
| libero_90 19 (KS3) | put the moka pot on the stove | 1/10 | **10/10** | trained composite 'turn on the stove and put the moka pot on it' |
| libero_90 20 (KS3) | turn on the stove | 0/10 | **10/10** | same composite (first half) |
| libero_90 33 (KS6) | close the microwave | 2/10 | **7/10** | 'put the yellow and white mug in the microwave and close it' |
| libero_90 47 (LR1) | pick up the cream cheese box and put it in the basket | 3/10 | **7/10** | 'put both the alphabet soup and the cream cheese box in the basket' |
| libero_90 46 (LR1) | pick up the alphabet soup and put it in the basket | 6/10 | 7/10 | same composite |
| libero_90 72 (LR6) | put the white mug on the plate | 1/10 | **10/10** | libero_10 6 composite (v2 without the prior: 1/10) |
| libero_90 70 (LR6) | put the chocolate pudding to the right of the plate | 2/10 | **6/10** | libero_10 6 composite |
| libero_10_task 8 (KS8) | put the left moka pot on the stove | 1/10 | **9/10** | 'put both moka pots on the stove' (11 episodes) |
| libero_spatial_task 0 | pick the akita black bowl NOT between the plate and the ramekin ... | 0/10 | **10/10** | v4b: COUNTERFACTUAL LAYOUT 1 ('next to the ramekin') for 6 chunks |
| libero_spatial_task 2 | pick the akita black bowl next to the plate ... (layout 2) | 1/10 | **6/10** | v4b: counterfactual layout 8 |
| libero_90 18 (KS3) | put the frying pan on the stove | 0/10 | 0/10 | no skill contains it |
| libero_90 71 (LR6) | put the red mug on the plate | 0/10 | 0/10 | no skill picks the red mug |
| libero_spatial_task 4 | ... on the top of the wooden cabinet ... | 0/10 | 0/10 | only its own layout in scene |
| total (13 tasks, v3/v4b) | | 17/130 | **82/130** | 19-20 episodes each, 7-21 min incl. evaluation |
| earlier versions | v1: goal_task 1 0 vs 0, object_task 1 3 vs 2; v2 (learned skill chosen): 47 5 vs 3, 72 1 vs 1, 10_task 8 6 vs 1; v4 (1 ep/arm): spatial_task 0 0 vs 0 | | | |

## Main findings (JOURNAL session 5 E90-E100; knowledge/meta_learning.md)
1. E91 GOAL CONTAINMENT: many new tasks are sub-goals of a trained long-horizon skill of the same scene; running that skill
   succeeds when the success predicate fires mid-way (0/10 -> 2/3-3/3 on 8 tasks, no learning). Sequences of 2 trained skills
   cover 'both X and Y' recombinations.
2. E92 a 24x24 pixel key of the first frame identifies trained scenes (>= 0.95) vs unseen ones (<= 0.82-0.90).
3. E99 SCENE HABIT: in a scene trained with one task the EMPTY instruction reproduces that task's motion (1-5 cm); a new wording
   perturbs the plan most at the start (13 cm). E93: an object noun moves only the first plan (~6 cm), then the reach commits.
4. E100 a zero-episode signal: a candidate's agreement with the scene habit (first-chunk distance to the empty instruction's)
   predicts its success (Spearman -0.56, p 1e-5, 53 candidates; -0.57 on the first 23); agreement with the new wording does not (+0.09).
5. E96/E97 RELABELLED DISTILLATION = learning the instruction: successes found by retrieval, relabelled with the NEW wording,
   distilled into a LoRA (~40 s): the VLA executes the new sentence itself (9, 9, 6 /10 vs plan 9, 8, 4 /10; frozen 0-1). The
   adapter is instruction-selective (moves only the taught sentence and near variants). From 2-4 successes it is unreliable.
6. E101 COUNTERFACTUAL LAYOUT: a new referring expression names the OTHER bowl of a spatial layout; it sits where another
   layout's trained bowl was, and showing that layout's frames for the reach sends the hand there (spatial_task 0 9/10 dev,
   10/10 held-out; spatial_task 2 6/10, 6/10). A bandit over layouts finds it; 1 episode per arm is fooled by hard initial states.
7. 10-step replanning alone helps on new tasks (frozen10 > frozen50) and is required by retrieved composites.

## Negative / open (E95)
Phase-switched composition (pick with skill A, place with skill B after the lift) - switch reliable, second skill drops or
misplaces the foreign object; place assist, proprio frame shift, cross-scene/cross-layout wordings: 0. Tasks with no
containing skill (frying pan, red mug, plate on stove, goal_task new pairings, object_task other objects) stay at frozen10.
Experience store: works mechanically (19's learned adapter offered on 20: 0/5, sentence-specific), no measured gain yet.

## Next steps
- Record per-chunk frames of trained object/goal/libero_10 tasks (tools: a frozen10 run with --save-obs, like
  references/reach_frames.npz) so counterfactual-layout arms exist outside the spatial suite (object_task: the target object
  of another layout); relax the scene threshold for layouts (spatial_task 4 had only its own layout above 0.93).
- Recombination without dropping the foreign object (phase-gated adapters, session 4); objects no skill picks (frying pan).
- Use E100 (habit agreement) as a free prior to rank candidates; pooled library adapter over all learned skills (E98, untested
  in sim).

# SESSION 4 (2026-10-31 20:18 - 11-01 04:18) - read this block first

## Verified this session (held-out 20-49, 30 episodes; frozen 0-1/30 on every swap row)
| task | program | held-out | previous best |
|---|---|---|---|
| spatial_swap 8 (layout NO entry was trained on) | `xs8_pg.py`: swap-2 adapter switched on after the frozen VLA's lift (+ descend) | **22/30** | 0 |
| spatial_swap 8 | `place_bank.py` v1: task-free place-memory bank (plate spot + known layout, from the policy's own activations) | **23/30** | - |
| spatial_swap 8, paraphrase of spatial_lan 8 (pairing never seen) | `compose_lan_bank.py`: canon_v16 + place_bank2 | 12/30 | - |
| spatial_swap 8, GATING ABLATION | same memory attached from the start (`xs8_s2ad_desc.py`) | 4/30 (vs 22/30 gated) | - |
| spatial_swap 0 | `place_bank2.py`: + plate search + feedback lever (v1 without lever: 0/30) | **9/30** | 8/30 (hybrid) |
| spatial_swap 7 (spot B, ~26 cm beyond the capture radius) | `xb_pm2.py`: spot-B memory self-distilled from an internal stall-breaker teacher (teacher alone 1/30) | **19/30** | 18/30 (hybrid) |
| spatial_swap 9 (spot B) | `pb5_r3.py` (pmB3, 39 own successes) / `place_bank5` (pmB2) / `xb_pm2` | **19/30** / 16/30 / 9/30 | 17/30 (hybrid) |
| ONE general entry `place_bank5.py` (earlier auto.py path) | swap 0 8, 2 22, 4 11, 5 16, 7 18, 8 13, 9 16 (/30) | 104/210 | per-task programs |
| ONE general entry `place_bank8.py` (= auto.py's swap path now) | swap 0 **11**, 1 **5**, 2 **26**, 4 **19**, 5 15, 7 18, 8 16, 9 **19** (/30) | **129/240** (8 layouts; frozen ~1/240) | swap 0 9, 1 0, 2 28, 4 13, 5 18, 7 18, 8 23 (best per-task programs) |
| composition (paraphrase x layout never paired) | canon + bank: spatial_lan 8 x swap 8 12/30; spatial_lan 7 x swap 7 (spot B) 13/30 | | |
| ablations (held-out) | memory ungated 4/30 vs gated 22/30 (swap 8); no lever 0/30 vs lever 9-11/30 (swap 0); lever deadband 4/30 (swap 0), 9/30 (swap 8) | | |
| trained layouts (no harm) | place_bank: spatial 8 25/30 (frozen 16); place_bank5: spatial 4 19/30 (12), spatial 7 26/30 (25) | | |
auto.py v2: swap adapters chosen by RETRIEVAL (place_bank8), no task-id registry; fallback carry_handback4. Held-out curve (notes/curve.md): 27 tasks, frozen 120/810 -> library 551/810.

## Main findings (details: JOURNAL session 4, knowledge/place_memory.md, discoveries.md #38-50)
1. E72/E87: a self-distilled layout adapter is a PLACE MEMORY reusable on another layout with the same destination, if switched on
   after the lift; once holding it is read from image + state (an empty instruction keeps ~the full shift). E77: attached from
   the start it drops the bowl (it carries a layout-specific carry-height plan).
2. E73b/E75/E83/E86: task-free retrieval from the policy's own vision features: plate keys at stored pixels (82/82 frames), known
   layout key (0.76), scene gate (goal scenes <= 0.61 vs spatial >= 0.715), contrastive keys for memories learned from use.
3. E81/E81b/E88: beyond the capture radius the first (executed) steps of every plan pull back toward the memorised place point,
   anchored on PROPRIOCEPTION (proprio shift -0.3 -> -7.1 cm; image swap: no effect); an endpoint lever moves only the plan's end.
   Executed-motion knobs break the stall; as a teacher (1/30 alone) they yield students at 19/30 (swaps 7, 9). Proprio shifts
   also open the descent gate (closed loop 0/20): not usable as a lever.
4. E82/E84: on layouts where OTHER objects moved, the reach is biased by the scene image early and then committed through the
   state; showing the trained layout's frames for the first 6 chunks fixes the grasp (swap 1: 0/10 -> 10/10) but costs where the
   grasp was fine (swap 8) -> replayed only with the memory learned with it (spot C, swap 1 dev 4-6/20).
5. Feedback lever toward the found plate: helps where the memory overshoots (swap 0 0 -> 9/30), hurts where it lands (swap 8 23 ->
   13-16/30 with v5/v8); a 5 cm deadband does not fix it (place_bank9: swap 0 4/30, swap 8 9/30). Toward a KNOWN layout's stored
   success point (grasp offset included): swap 4 13 -> 19/30, swap 2 22 -> 26/30 held-out (place_bank8).
6. Negative: closed-form edits as place memories (E71 transfer 2/10; E85 imitation of executed motion 1/10); chained curriculum from
   unsuccessful carries (0/10); swaps 3, 6 (~40 cm, moved picks) and goal_swap 8 (moved bowl, marginal grasp; plate search works in
   goal scenes) stay ~0; goal_lan 3/5 untouched this session.

## Next steps
1. The found-plate lever on the place-memory path: needed on swap 0 (0 -> 8-11/30) but costs on swap 8 (22-23/30 without, 9-16
   with; not the release knob: place_bank10 10/30; not fixed by a 5 cm deadband: 9/30). Find a state-based rule for WHEN it should
   act; E89: the plate-centre goal is wrong for grasps that hold the bowl off-centre (swap 8 lands ~7 cm from it) -> estimate the
   bowl-in-hand offset (wrist view / grasp geometry) instead; then re-verify the single entry on all layouts.
2. Pick problems (swaps 3, 6, goal_swap 8): the counterfactual-scene reach fixes picks of objects that did NOT move; moved picks
   need a pick memory / reach retargeting found from the image (the session-3 reach knobs need a tracked offset).
3. Destinations > 30 cm (swap 6, swap 3): the stall breaker covers ~26 cm; try chaining memories (A then B-like) or executed-motion
   knobs with larger caps.
4. For the reserved-suite transfer: knowledge/recipes.md (session 4 section) is the recipe; memories/keys are scene-specific and must
   be grown on a new scene from a teacher's few successes.

# SESSION 3 (2026-10-30 20:08-) - read this block first

## Verified this session (held-out 20-49; frozen 0/30 on every row)
| task | program | held-out | previous best |
|---|---|---|---|
| spatial_swap 2 | `kbdistil_swap2.py`: adapter self-distilled (25 s) from 6 successes of the internal knob controller, alone | **28/30** | 20/30 (carry_handback2) |
| spatial_swap 2 | `dest_swap_kb.py`: internal controller, 8-knob interface (VLA performs every action) | **18/30** | 9/30 (dest_swap_fb) |
| spatial_swap 2 | `kbdistil_swap2_one_k1a.py` / `_k1b.py`: adapter from ONE self-generated success (one-shot; both verified) | **16/30, 19/30** | - |
| spatial_swap 2 | `kbdistil_swap2_L11.py`: minimal adapter, ONE expert layer (L11 q/v, 18.6k of 323k params), same 6 successes | **17/30** | - |
| spatial_swap 2 / 5 | `closedform_swap{2,5}_descend.py`: TRAINING-FREE closed-form edit of one matrix (expert L11 v_proj, E71; fit from 6 / 3 teacher successes) + descend assist | **7/30 / 10/30** | swap 5: 8/30 (carry_handback2) |
| spatial_swap 5 | `kbdistil_r3_swap5.py`: ROUND 3, adapter from 20 self-generated successes (teacher + its own students), alone | **18/30** | 13/30 (round 2, 10 successes), 8/30 (carry_handback2) |
| spatial_swap 4 | `kbdistil_all_swap4_descend.py`: adapter (6 successes) + descend assist (z knob when stalled) | **10/30** | 11/30 (carry_handback2); round 3 (14 successes) also 10/30 |
| spatial_swap 2 / TRAINED spatial 2 | `swap_bank.py`: AdapterBank retrieved per episode from VLM-L2 image-token activations | **22/30** / 27/30 (frozen 23/30: no harm) | - |
| spatial_swap 5 + the spatial_lan 5 PARAPHRASE (unseen combination) | `compose_lan_swap.py`: canon_v16 rewrite + the swap-5 adapter (each alone 0/10 dev) | **10/30** | - |
auto.py: `adapters/registry.json` (verified adapters for spatial_swap 2 and 5). Panel v092 41/80 (v071 40, v056 40; gains are off-panel).
Held-out learning curve (tools/curve.py -> notes/curve.md): 25 verified tasks, frozen 119/750 -> library 509/750 (21 tasks above frozen).

## Main findings (details: JOURNAL, knowledge/action_expert.md (synthesis), network_map.md, discoveries.md #15-37)
1. E42/E49: the WHOLE ACTION is 8 near-independent closed-form knobs at action-expert L0 (endpoint x/y/z, rotations, gripper,
   speed; pinv of the mean feature Jacobian; gain 0.86-1.10 on unseen tasks, cross-talk < 0.1, transfers to goal scenes; also knobs
   on the executed 10 steps). E55: dense (~256 of 2048 neurons per knob). E58: the natural destination is NOT carried in the expert
   MLP stream (patching it reproduces 0%): it is re-read from the prefix by cross-attention; the knobs are a control input that
   overrides the plan. Library: steerlib/knobs.py.
2. Placing: LIBERO succeeds on CONTACT of the held object (E54: gripper closed at every success, frozen VLA included), so the
   'release bottleneck' is a DESCENT bottleneck. E60: in hovers the VLA plans no descent (-0.1 cm / 10 steps); a state at the
   memorised place point (virtual frame) or trained-layout images restore it (-4.0 / -3.5 cm) -> why hand-back hybrids work and
   the internal lever alone hovers. Gripper plan (still true): release is a global phase judgement (E43), counts down 10 steps per
   re-plan in distribution but freezes in swap hovers (E47), is a switch not a clock (E48); the gripper knob is a selective release
   lever (E44: 0.6 cm side effect vs 22-25 cm for neuron #1855).
3. Steering x adapter: E45 knobs and adapters add linearly; E50 self-distillation of the INTERNAL controller beats its teacher
   (dev 9/10 vs 4/10; held-out 28/30) because the teacher's actions are the VLA's own: same task and recipe, the hybrid's 9
   successes distil to 2/10 vs 9/10 from kb's 6 (E68; E57: frozen-VLA loss on the carries 0.58 vs 1.07); E52 the adapter re-memorises the place point for that instruction (not
   image reading); E51 sample efficiency 1-3 successes -> 1-3/10, 6 -> 9/10; E59 merging two adapters that encode the
   SAME correction by summing their deltas looked good offline (0.90 of the shift) but overshoots in closed loop (1/10); swap_bank.py: AdapterBank retrieved from VLM-L2 agentview-token
   activations picks the right adapter or none (trained layout, same instruction) 30/30 (E53, E56); without the gate the swap-2
   adapter takes the trained layout from 10/10 to 0/10 (dev), with it 27/30 held-out (frozen 23/30).
   Sample efficiency on swap 2 (unseen eps): ONE self-generated success -> 5/10 and 8/10, two -> 9/10 and 9/10, six -> 9/10.
   E62: the adapter's correction is spread over all expert layers, mostly in the value projections (v 0.66 vs q 0.28); but a
   restricted adapter on the single destination-reading layer L11 suffices for 7/10 dev, 17/30 held-out (E69).
4. Gating (paper target 2), HELD-OUT on spatial_swap 2 with the same tracking and lever: gated on holding + feedback 18/30 |
   gated + fixed dose 0/30 | always on + fixed dose 0/30 | always on + feedback 0/30: WHEN and HOW STRONGLY are both necessary. For an adapter
   the opposite: switching it on only after the grasp hurts (swap 4: 2/10 vs 6/10 always on, dev) - it encodes whole trajectories. Assists fired on stall
   (dev): swap 4 adapter alone 0/10, + release 2/10, + descend 4/10 (every success right after the assist fired).
5. Composition (target 3): language entry (canon) x layout entry (self-distilled adapter) on a paraphrase x swap combination never
   used in development: 7/10 dev, 10/30 held-out; each entry alone 0/10.
6. E61: the VLA descends to place only when its proprio state is within ~10 cm of the memorised place point (capture radius):
   swap shifts of 15-26 cm are outside it.
7. E63/E64/E66: WHERE the robot goes is set in the last ~3-5 of the 10 flow-matching steps by every route: the policy's own reading
   of the instruction (prefix-KV swap at the last 5 steps 94%, first 5 steps 6%), the knob (last 3 steps 83-96%) and the learned
   adapter (last 5 steps 81%); early flow steps are an instruction-independent prior that later steps wash out. In closed loop,
   the kb lever applied only at the last 3 flow steps keeps its effect: held-out 15/30 vs 18/30 (n.s.; dev 16/40 vs 11/40 was noise).
8. Iterated self-distillation (students' own successes): spatial_swap 5 held-out 13/30 (10 successes) -> 18/30 (20) -> 15/30
   (29: plateau); swap 4 10/30 -> 10/30. Bootstrapping on swap 2 from ONE teacher success: 5/10 -> 7/10 (dev unseen) after one round of own data.

## Negative / limits
- goal_swap: the reach knobs make the VLA grasp moved objects (21/25 grasps, swap_pp.py), but destination tracking fails: 0/25.
- goal_lan 3 by composition (open drawer, pose reset, the VLA's own carry retargeted into the self-located drawer, open_knob_place.py):
  the carry keeps the grasp and reaches the target (0.6 cm), but the rim-held bowl lands on the drawer front: 0/25.
- Controller variants (model-predictive on the 50-step endpoint, commit to a chunk, stall-feedback, executed-motion deadbeat,
  internal hand-back) did not beat kb; spatial_swap 0/7/9 remain limited by tracking precision (keep carry_handback4 there).
- spatial_swap 1 = bowl and plate exchanged (pick moved too): perception-free place exploration 0/20; exchange hypothesis with
  reach + velocity knobs 0/10 (no lift after off-memory grasps, drops).
- Stacking the swap adapter on the hybrid (ch4_adapter) = hybrid alone (5/10 each); relabelling hybrid carries with knob-steered VLA
  chunks (relabel_distill.py) 0/10; distilling the raw hybrid data works only weakly (swap 7 4/10, swap 2 2/10).

## Next steps
0. For the reserved-suite transfer: follow knowledge/recipes.md (swap): references -> internal teacher (dest_swap_kb) -> self-distil
   from the VLA's own successes (1 success already gives 16-19/30 on swap 2) -> registry.json; swap_bank for safe reuse.
1. Closed-form (training-free) edit of expert L11 v_proj (E71): min-norm Jacobian pseudo-inverse in weight space, 49 teacher obs:
   offline 0.78-0.98 of the lever shift on unseen eps; held-out 7/30 (swap 2) and 10/30 (swap 5, from 3 successes) with the descend
   assist (trained adapters 17-28/30). Next: constrain
   the fit on more states (whole trajectories, z/rotation), low-rank (rank 8) solution, or iterate the fit on the edited model.
2. Teachers for swap 0/7/9 whose actions are the VLA's own: kb4 (kb + virtual-frame hand-back) did not help (0/5 on 7/9); beyond
   ~20 cm the internal levers lose the grasp/lift (swap_vel on swap 1). Saved obs during a virtual frame hold the virtual state.
3. A 'where' signal better than feature tracking: the wrist view at the hover (E29/E60) for the last few cm.
4. PANEL2 (tools/panel.py panel2: spatial_swap 4/5/9) exists; 5 dev eps per task did not separate versions (v056 = v080 = 8/15):
   the learning curve for swap tasks needs held-out numbers or more episodes per task.

# SESSION 2 (2026-10-27 16:40-00:40) - read this block first

New verified: **spatial_lan 0 canon_v15 22/30 vs frozen 10/30 (PROMOTED)** -> all 10 spatial_lan tasks promoted.
auto.py now = canon_v16 for *_lan (v15: fallback fix + coordination article; v16: + dialect deletion of 'top of', goal_lan 8 9/10).
Development panel (tools/panel.py, notes/panel.md; 16 fixed tasks x eps 0-4): frozen 5/80, v033 (end of session 1) 35/80.
The current version was NOT scored (GPU starved, see below): run `tools/panel.py <latest version>` first next session.
Discovery ledger: knowledge/discoveries.md (method, data, cost for every intervention; operator paper target 1).

## Main finding: the action expert's first layer carries a LINEAR, SHARED planar motion code (destination and reach)
- E37 (gradient search, 9 sites): one additive vector at expert L0 moves the predicted place point by 79% of 8 cm on 5 unseen
  tasks (0.2 cm off-axis); the same search in any VLM layer <= 6%. E37b closed loop (gated on holding): the VLA carries and
  RELEASES BY ITSELF 7.1-7.9 cm from its memorised place point (3/3).
- E40 (control view): the Jacobian of the chunk endpoint w.r.t. an added vector at expert L0/L4/L8 is the SAME for every
  observation (cos 0.93) and rank ~2. Its pseudo-inverse is a closed-form destination interface, no training, ~1 GPU min:
  gain 1.00 / 0.3 cm off-axis at 8 cm, 0.97 at 20 cm on unseen tasks (gradient-trained interface E39: 0.60; single vector 0.79).
- E41: reaching observations share the code (Jacobian cos 0.86 with the holding one; pinv gain 0.92): the same interface can
  retarget the GRASP (untested in closed loop; for goal_swap where the pick object moved).
- dest_swap_fb (programs/candidates): the VLA performs every motion and the release itself on spatial_swap 2; the program only
  (a) tracks the plate in the image, (b) feeds the tracked offset into the E40 interface while holding, (c) corrects the
  interface input by integral feedback near the goal. Open loop: x drifts, no release (0/2). With feedback: 3/5 dev (eps 1-3;
  frozen 0/10). VERIFY requested 22:50 (driver running at the end of the session). A gated release through the gripper-switch
  neuron (E28) is in v3 but never fired (the VLA released by itself in every success).
- dest_swap_fb2.py (v4b): feedback engages after the transport (not by distance) and the lever is LATCHED until the release:
  spatial_swap 4 ep 0 success (v3 failed: its 'lifted above grasp height' gate switched the lever off during the descent because
  the bowl is picked from the drawer above the plate - a clean example of why the WHEN of an intervention matters).

## Other results
- goal_lan 3 skill composition (open_then_place.py): sequencing works; the opened drawer is located from the robot's own pull
  motion; a sub-skill must restart from the start pose INCLUDING orientation (else the VLA drifts or grasps the wine bottle);
  but the rim-grasped bowl slips during program carries, 0/5 in every variant. Idea for next time: retarget the VLA's OWN carry
  ('put the bowl on top of the cabinet') with the E40 interface toward the self-measured drawer, instead of a program carry.
- Operator's paper targets: (1) ledger; (2) gating: open-loop vs feedback on the internal lever (0/2 vs 3/5 on the same task);
  always-on vs gated not yet run; (3) general entries: E40 interface + tracking is task-independent; (4) panel tool.
- GPU: from ~18:05 an outside graphics workload (no CUDA process visible; Firefox/GNOME) time-sliced the GPU: matmul 4 TFLOPS,
  simulator episodes 5-10 min instead of 5-20 s. Batch lab work (16 obs per forward: 9x throughput). Operator notified.

## Next steps (session 3)
1. Score the panel for the latest version; check VERIFY dest_swap_fb spatial_swap 2.
2. dest_swap_fb2 (latched, v4b) on spatial_swap 2 (all eps), 0, 4, 5 (y shifts), 9, 7 (x shifts); verify the best; then the
   reach interface (directions/reach_pinv_L0.pt) for goal_swap (moved bowl). Compare with carry_handback4 on the same eps.
3. Gating ablations for paper target 2: GATE=always; FB=0 vs 0.5 on more episodes; release lever with a radius matched to the
   tracking error (~2-3 cm).
4. goal_lan 3: VLA carry retargeted by the interface into the self-measured drawer.
5. Sparse lever search (steerlib/levers.py, E38 script ready) on the destination code: how many neurons carry it?

# Code-as-Steering: state of the research (session 1, 2026-10-26 16:40 - 10-27 00:10)

Read this first; details and numbers in `JOURNAL.md`, mechanisms in `../knowledge/`, functions in `../steerlib/README.md`.

## Verified on held-out initial states 20-49 (driver, library/INDEX.md)
| task | program | frozen | program |
|---|---|---|---|
| goal_lan 7 | canon_rewrite (text rewrite, 'turn on the stove') | 1/30 | 29/30 |
| goal_lan 0 | canon_v5 | 11/30 | 26/30 |
| goal_lan 6 | canon_v5 | 6/30 | 18/30 |
| spatial_lan 1 | canon_v6 | 0/30 | 22/30 |
| spatial_lan 5 | canon_v6 | 0/30 | 24/30 |
| spatial_lan 6 | canon_v6 | 0/30 | 27/30 |
| goal_lan 7 | lexedit_live (IN-NETWORK, text unchanged, live layer-1 edit) | 1/30 | 29/30 |
| goal_lan 8 | lexfacts_mask (IN-NETWORK: stored fact from another sentence + pad-deletion) | 0/30 | 25/30 |
| goal_lan 9 | lexedit_live (IN-NETWORK) | 15/30 | 26/30 |
| spatial_lan 3 | canon_v7 | 1/30 | 24/30 |
| spatial_lan 2 | canon_v7 | 3/30 | 10/30 (p=0.03) |
| spatial_lan 4 | canon_v13 | 0/30 | 21/30 |
| spatial_lan 7 | canon_v12 | 0/30 | 24/30 |
| spatial_lan 8 | canon_v13 | 0/30 | 19/30 |
| spatial_lan 9 | canon_v12 | 0/30 | 20/30 |
| **spatial_swap 2** | carry_handback2 (VLA picks; program carries above the image-tracked plate; hands back with a virtual-frame state) | 0/30 | 20/30 |
| **spatial_swap 4** | carry_handback2 | 0/30 | 11/30 |
| **spatial_swap 5** | carry_handback2 | 0/30 | 8/30 |
| **spatial_swap 0** | carry_handback4 (+ nudge-and-retry) | 0/30 | 8/30 (v2: 3/30) |
| **spatial_swap 9** | carry_handback4 | 0/30 | 17/30 |
| **spatial_swap 7** | carry_handback4 | 0/30 | 18/30 |
| goal_lan 1 / 2 | lexfacts (in-network) | 27/30, 22/30 | 30/30, 26/30 (not significant: strong baselines) |
| spatial_lan 0 | canon_v7 | 10/30 | 15/30 (not significant) |
Not significant: approach_handback goal_swap 9 4/30 (p=0.056). All requests processed (library/INDEX.md).

## Development results not verified (eps 0-19)
goal_lan 4 lexfacts 17/20 dev (held-out 24/30 vs 23/30, n.s.); fresh paraphrases (8 new sentences, rewrite 0.25 -> 0.73; in-network 0.35 -> 0.75);
new styles with canon_v14 ('could you ...' 0/5 -> 4/5, 'I want ...' 3/5 -> 4/5, '... goes on ...' 3/5 -> 5/5).
Swap (hand-back hybrids: the VLA picks, the program carries above the image-tracked destination and descends, then hands
back to the VLA with a virtual-frame state so its own final alignment/release runs while the cameras show the real plate;
v4 adds nudge-and-retry when it hovers): dev spatial_swap 0 9/15 (v4), 2 5/5 (v4), 9 4/5 (v4), 4 8/15 (v2), 5 5/15 (v2),
7 2/5 (v4); 1, 3, 6, 8 ~0 (tracking). Frozen 0/10 everywhere. Earlier swap attempts (virtual frame,
open-loop carry, destination knob, place-only virtual frame) all 0.
Unsolved: goal_lan 3 (needs a 2-step skill), goal_lan 5 ('push' exists only in the twin), goal_swap (approach_handback under
test), spatial_swap tasks where tracking fails (E30).

## Generalisation to FRESH paraphrases (written before any result; trained goal/spatial tasks, task excluded from the dialect)
8/8 improved, mean success 0.25 frozen -> 0.73 with the canon_v13 rewrite (JOURNAL 20:55). In-network (live layer-1 edit,
text unchanged) on the 4 substitution paraphrases: 0.35 -> 0.75, equal to the text rewrite.

## What we learned (mechanisms)
1. Paraphrase failures are lexical: unknown verbs are represented like object nouns; possessives like end-of-sentence (E02).
2. The action expert reads the instruction as (token KV, rotary position) pairs through its cross-attention (odd) layers;
   the verb lives in the verb token's own KV at every VLM layer, no summary token (E15, E22, E23).
3. Hence in-network fixes: a closed-form layer-1 weight edit teaches 'switch'='turn' (fit on 1-2 observations; a fact
   learned on one sentence transfers to others, E16, E18); exact word deletion by padding (E22). They cannot insert or
   reorder words (structural paraphrases need the text rewrite).
4. Word identity is dense: >256 neurons needed (E19). Function words matter as much as verbs (E25): wordings are memorised.
5. Targets are memorised per instruction; the image barely moves them (E11, E17). The destination is a continuous function of
   the destination noun's representation (E20, closed loop too), but only among destinations trained with that object (E24),
   and spatial destinations are hard-wired (E21). Probe directions, state shifts and image-attention boosts are not levers.
6. Distilling one self-generated success into a LoRA adapter teaches the raw paraphrase (spatial_lan 1: 3/5 from 1 episode,
   4/5 from 3), but adapters do not transfer across tasks, and self-training on 3 successes did not beat the program.
   For swap, an adapter trained on 7 self-generated hybrid successes gives the VLA alone only 1/10 (program 8/15): few-demo
   fine-tuning is far below the program here.

## Sample efficiency of each learned component
| component | what it learns | data needed | result |
|---|---|---|---|
| canon rewrite (v5-v14) | translation into the training dialect | none (general LM + the trained instructions, twin excluded) | 9 verified PROMOTED tasks |
| lexical fact (edits/*.pt) | 'unknown word = known word' at VLM layer 1 | 1 sentence pair + 2 observations | transfers to other sentences/tasks (goal_lan 1/2/4/9; fresh 'set') |
| live lexical edit | same, fitted at run time | 1 observation (the episode's first) | goal_lan 7 29/30, goal_lan 9 26/30 held-out |
| pad-deletion rule | drop out-of-dialect words | none | goal_lan 8 25/30 held-out (with a fact) |
| LoRA adapter (lan) | paraphrase -> behaviour | 1 self-generated success (3 chunks), ~15 s training | spatial_lan 1: 3/5 (frozen 0/10); 3 eps 4/5 |
| LoRA adapter (swap) | new layout | 7 self-generated hybrid successes | 1/10 (program 8/15): not enough |
| swap references | memorised pick/place points + layout image | 3 frozen trained-suite episodes per task | carry_handback2: spatial_swap 0/2/4/5 5-8/15 dev |

## Entry point
`programs/candidates/auto.py` (dispatch by suite) + `tools/precompute_canon.py`; how-to in `knowledge/recipes.md`.

## Transparency note
Several general-rule rewrites coincide exactly with the original trained wording of the target (goal_lan 7 'turn on the stove';
spatial_lan 3, 4, 7, 9 via canon v7 / frame fill / completions). Every word comes from the paraphrase itself or from OTHER
trained sentences (twin excluded from all statistics); the operator accepted canon on this basis, flagged here for review.

## Rules learned the hard way
- Reserved: libero_object_lan, libero_object_swap, libero_10_lan (never touch). Programs never read sim state or BDDL.
- Canon must hit its cache in parallel simulator runs (two Llama-2-7B loads = CUDA OOM); precompute in one process.
- Queue chaining: never pkill/pgrep with a pattern that matches the shell running it (use bracket patterns, scripts).

## Next steps (for the next session)
1. goal_swap: perception is the bottleneck (several large moves per layout; E36). Try object-specific templates from
   footprints of EVERY object (not only the picked one), more reference frames, re-tracking during the episode, then
   approach_handback (pick + place hand-backs) - it already works when tracking is right (goal_swap 9 3/15).
2. spatial_swap: carry_handback2 is at 33-53% on 4 tasks; failures = tracking (E30/E34) and, with correct tracking, a
   few-cm offset after the hand-back: the VLA hovers and never releases because its wrist view does not show 'bowl over plate'
   (JOURNAL 22:55) -> add wrist-camera alignment before the hand-back. Voting (carry_handback3) did not add overall; combine voting with a consistency check against the VLA's own
   predicted place point.
3. In-network structural fixes: the policy reads (token, rotary position) pairs (E22); inserting tokens into padding slots with
   assigned position ids would make insertions possible inside the network (only deletions/substitutions are done so far).
4. goal_lan 3 (two-step skill whose second step only the twin teaches) and goal_lan 5 ('push' only in the twin): need a new
   mechanism (e.g. skill composition from other suites) - none found.
5. Swap self-improvement: rank-8 q/v LoRA on 7 hybrid successes gave 1/10; try MLP targets, higher rank, more episodes.
