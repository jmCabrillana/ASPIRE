# steerlib index

Every reusable function of the steering library, with the evidence behind it. "Seed" rows were written by hand to start the
library and have no evidence yet. Evidence numbers: development episodes unless marked "held-out" (driver, episodes 20-49).

## canon.py: instruction canonicalisation (translate into the policy's training dialect)

| function | what | evidence |
|---|---|---|
| `canon.canonical(instr, exclude=(trained suite, task id), w, version)` | noisy-channel rewrite: argmax w*prior(c) + log P_LM(x\|c) + log P_LM(c\|x); content words kept, edits only in verb slots / function words; the twin task is excluded from the dialect; results cached in `notes/canon_cache.json` | goal_lan 7: v2 20/20 dev, **held-out 29/30 vs frozen 1/30 (PROMOTED)**; goal_lan 0: v5 18/20, **held-out 26/30 vs 11/30 (PROMOTED)**; goal_lan 6 v5 11/20 vs 2/10; goal_lan 1/2/4: 9/10, 10/10, 10/10 vs 7, 7, 8 of 10; spatial_lan (v6) 1: 19/20, 5: 16/20, 6: 16/20 (frozen 0/10 each); spatial_lan 3 (v7) 4/5 vs 0/10 |
| settings | `SCORER["name"]` (SmolVLM2-500M default, `NousResearch/Llama-2-7b-hf` = v4+), `PRIOR["kind"]` (`bigram`, `unseen` = v5, `unseen23` = v6, `unseen234` = v7), `MULTI` (`on`: multi-word prepositions v6; `compound`: verb phrase + article v7; `complete`: dialect noun-phrase completion v8; `beam`: beam search v9, worse) | dev set (`tools/canon_devset.json`, 24 own paraphrases): v3 16/24 exact, v4 19/24, v5 20/24 (F1 0.986), v6 20/24, v7 19/24, v9 18/24 |
| `canon.Dialect(exclude)` | bigram / n-gram statistics of the trained instructions minus the twin; `unseen`, `unseen_n`, `logp` | |
| `canon.possessive(words)` | "the A's B" -> "the B of the A" (general English) | goal_lan 0 (cabinet's middle drawer) |
| `canon.frame_fill(original, exclude, extra, top)` (v12) | dialect sentence frames (content words -> slots) filled in order with the paraphrase's content words (+ dialect completions such as 'black' before 'bowl'), ranked by Llama equivalence; used as fallback when a verb stays untranslated (programs/candidates/canon_v12.py) | spatial_lan 7/9: fills 'pick up the black bowl on the stove/cabinet and place it on the plate' (sim pending) |
| `canon.snap_tail(rewrite, original, exclude)` | clause retrieval for the tail after 'and' | no change on spatial/goal (Llama prefers copies) |
| `canon.Dialect.seen(ngram)` | n-gram occurrence in the trained instructions | used by lexfacts_mask deletion rule |
| `canon.completions(dialect)` | noun-phrase completions learned from n-gram statistics ('black' before 'bowl', 'of the cabinet' after 'drawer') | changes only goal_lan 3 rewrite; untested in sim |

| `canon.coord_article(sentence, exclude)` (v15) | general English determiner repetition: 'the A and B' -> 'the A and the B' for a bare noun B (noun = used after 'the' in the dialect) | spatial_lan 0 with the v15 fallback fix: **held-out 22/30 vs frozen 10/30 (PROMOTED)**; changes no other goal/spatial rewrite |
| programs `canon_v15.py` / `canon_v16.py` | v15 = v14 + fallback fix (a dialect noun after 'and' is not an untranslated verb) + coord_article; v16 = v15 + dialect deletion of out-of-dialect 'on top of the X' (text twin of lexfacts_mask) | v16: goal_lan 8 9/10 dev (v033 auto 0/5); `auto.py` uses v16 |

Limits: verbs that only the twin uses cannot be produced (push for goal_lan 5: 0/10); 'on top of the plate' (goal_lan 8) is kept
by the LM (0/10); goal_lan 3 needs a two-step skill (drawer opens with 'open the top drawer of the cabinet', placing fails).

## lexedit.py + residual.py: in-network language fixes (text unchanged)

| function | what | evidence |
|---|---|---|
| `residual.record(vla, layers)` / `patch(vla, spec)` / `add(vla, spec)` / `install(ctx, spec)` | record / replace / add the VLM residual stream after layer L at chosen token positions (prefix pass; the expert reads the patched KV) | E15 map (verb token at L0: 96% of a rewrite; no other token carries it) |
| `lexedit.align(x, c)` | token positions of x that differ from the rewrite c (replace/delete blocks) | |
| `lexedit.collect / fit(lab, obs, x, c, L)` | keys (neuron activations of x's differing tokens) and values (the residual the rewrite has there) -> multi-pair closed-form edit of layer L's down projection (steer/edit.py) | E16: L1 edit from 2 obs reaches the patching bound (R 0.71-0.95), side effect 0.12-0.20 cm |
| `lexedit.apply_ctx(ctx, delta, L)` / `lexedit.applied(vla, delta, L)` | apply an edit for the episode (ctx.edit_weights, restored) / offline | |
| stored facts: `library/edits/*.pt` + `facts.json` (tools/make_fact.py) | 'place'->'put' (from goal_lan 9 or 1), 'switch'->'turn' (goal_lan 7); 1 sentence + 2 observations each | E18 transfer R 0.69-0.82; SIM lexfacts (transfer only): goal_lan 1 19/20 (frozen 7/10), 2 19/20 (7/10), 4 17/20 (8/10), 9 14/20 (5/10) |
| pad-deletion (in `programs/candidates/lexfacts_mask.py`) | delete words inside the network by marking them as padding in embed_prefix (attention + rotary positions close up) | E22: exact (R 0.995) vs plain attention masking R 0.61; SIM goal_lan 8 18/20 (frozen 1/10) with the place->put fact |
| programs | `lexedit_live.py` (fit live on the first observation from the canon rewrite): goal_lan 7 19/20, 9 10/10; fails on structural paraphrases (spatial_lan 1/5, goal_lan 0: insertions/reorderings) | sim |

## analysis.py: offline lab helpers

| function | what | evidence |
|---|---|---|
| `analysis.load()` | (policy, Lab, Neurons) on the GPU | |
| `analysis.tokens(instr)`, `analysis.spans(instr)` | instruction tokens as the policy sees them; prefix slices (177 tokens: image 0:64, wrist 64:128, lang 128:128+n, pad, state 176) | verified from attention shapes |
| `analysis.path(chunk)`, `summary`, `dist` | cumulative eef displacement of a chunk (0.0095 m per action unit per step, measured), summaries, path distance | |

## bank.py: activation banks

| function | what | evidence |
|---|---|---|
| `bank.build(lab, files, layers, where, extra_labels)` | steer.interp Bank with real-token language segments plus first/last-token keys and custom labels | E11 probes |

## attention.py: attention interventions

| function | what | evidence |
|---|---|---|
| `attention.patch(m, bias_fn, record)` / `patch_ctx(ctx, bias_fn)` | add a logit bias per (layer, query range, key range); optional recording of attention probabilities | E06: image-attention boosts do not retarget swap reaches (negative); E07: noun-token attention does not localise objects (negative) |
| `attention.segment_bias(segments, amount, layers, queries)` | bias on key segments for expert or prefix queries | E06 |

## scene.py: image-only perception (agentview)

| function | what | evidence |
|---|---|---|
| `scene.patch_features(vla, img)` | the policy's own SigLIP patch features (32x32x768) in raw image orientation | E08: finds the moved bowl in goal_swap 1 (5/5 frames) |
| `scene.region(F, px, tau, radius)` + `scene.track(F_ref, mask, F_live)` | grow an object region in the reference by feature similarity; feature-template matching for its displacement | E14 (tau 0.3, radius 4): plate displacement error 2 cm (3/3) on spatial_swap 0, 1-5 cm on 2/3 of spatial_swap 1; fails for very large moves (goal_swap 1 stove, 63 cm) |
| swap programs (`programs/candidates/carry_handback2.py`, `approach_handback.py`) | VLA picks (or program approaches the tracked pick object and hands back); program carries above the tracked destination and descends; hands back to the VLA with its state shifted by the tracked displacement so its own final alignment/release runs with the cameras seeing the target | HELD-OUT (frozen 0/30 each): spatial_swap 2 20/30, 4 11/30, 5 8/30 (carry_handback2); 0 8/30, 9 17/30 (carry_handback4 = + nudge-and-retry); dev goal_swap 9 3/15 (approach_handback); fails when tracking fails (E30, goal-scene destinations) |
| `scene.project(X)`, `scene.backproject(px, z)` | fixed agentview camera model (sensor calibration; accepted by the operator for now) | gripper annotations within 4 px in u; grasp points within 5-15 px of grasped objects' footprints |
| `scene.table`, `footprint`, `blobs`, `hist`, `find_moved`, `locate`, `disc_mask`, `patch_mask` | colour/footprint utilities | footprints useful for references; colour matching failed (bowl vs stove) |

## gates.py / interventions.py (seed)

| function | what | evidence |
|---|---|---|
| `gates.gripper_closed(obs)` | gripper closed | used by carry_to_target |
| `gates.phase(obs, memory)` | reach / hold / after | used by virtual_frame |
| `gates.attention_share(internals, layer, segment)` | attention share of the action tokens on a segment, previous chunk | seed |
| `interventions.push(ctx, direction, layer, sigmas)` | additive steering term from a stored direction | seed (the pilot's mean-difference directions: no effect) |
| `interventions.ablate(ctx, module, unit, scale)` | remove or amplify one direction in a module's output | seed |
| `interventions.scale_output(ctx, module, factor)` | rescale a module's output | seed |

## levers.py: lever discovery by minimal sufficient intervention (session 2)

| function | what | evidence |
|---|---|---|
| `levers.sparse_neurons(lab, examples, where, layers, l1, steps)` | proximal-L1 gradient search over the MLP neurons of several layers at once (added activations at down_proj inputs) so predicted chunks match targets; the support is the discovered lever, sorted by residual-space size | E38 (running) |
| `levers.apply(policy, sol, scale, keep)` / `levers.install(ctx, sol)` | apply offline / in a program; install returns a dict whose 'scale' the program sets per chunk (state-dependent dose, 0 = off) | |

## Learned vectors (steer.lab.optimize_vector; library/directions/)

| entry | what | evidence |
|---|---|---|
| `directions/dest_expert0_y8.pt` | additive vector at action-expert layer 0 MLP output (all action tokens) learned to move the predicted place point by +8 cm in y from 18 holding obs of trained spatial tasks 0-4 | E37: on 5 OTHER tasks 79% of the wanted shift, 0.2 cm off-axis; VLM-layer vectors <= 6%. Closed loop: pending |

| `directions/dest_iface_L0.pt` | E39 gradient-trained linear interface M (720 x 2), v = M @ (dx, dy) | offline gain 0.60 on unseen tasks (under-trained, 50 steps) |
| `directions/dest_pinv_L{0,4,8}.pt` | E40 CLOSED-FORM interface: P = pinv(mean endpoint Jacobian) (720 x 2), v = P @ (dx, dy); no training (one backward per obs) | offline gain 1.00, 0.3 cm off-axis (8 cm), 0.97 (20 cm) on unseen tasks; closed loop: see dest_swap_fb |
| `directions/reach_pinv_L0.pt` | E41: same closed-form interface computed on REACHING observations (retargets the predicted reach) | offline gain 0.92 on unseen tasks; not yet used in a program |
| programs `dest_vector.py`, `dest_swap.py`, `dest_swap_fb.py`, `dest_swap_fb2.py` (v4b: feedback after the transport, latched lever) | the VLA does all motion; the program sets its INTERNAL destination: lever at expert L0 gated on holding, dose = tracked offset (image), optional integral feedback on the lever input near the goal (FB, FB_RADIUS) | E37b: +7.1..7.9 cm closed-loop shift (trained scene, 3/3); spatial_swap 2: open loop 0/2, feedback 3/5 dev (frozen 0/10), VERIFY requested; fb2: spatial_swap 4 1/1 |


## knobs.py: closed-form action knobs at the action expert (session 3)

| function | what | evidence |
|---|---|---|
| `knobs.load(phase, layer, kind)` / `knobs.vector(K, x=, y=, z=, rx=, ry=, rz=, grip=, speed=)` | stored pinv knobs (E42 `knobs_{reach,transport,prerelease}_L{0,4,8}.pt`; E49 `early_{transport,reach}_L0.pt`); vector for wanted feature changes, the other features held | E42: gain 0.86-1.10 per feature on unseen tasks, cross-talk < 0.1; E42b goal scenes 0.85-1.15; E49 executed-motion knobs gain 0.88-0.94 |
| `knobs.install(ctx, layer, get_vec)` | hook that adds a per-chunk vector at an expert layer's MLP output (all action tokens, all flow steps) | used by dest_swap_kb (held-out 18/30), swap_pp, dest_swap_v |
| `knobs.predict(ctx, obs)` | the VLA's own chunk inside a program (one extra forward pass, queue untouched) -> model-predictive doses | dest_swap_mpc / dest_swap_v |
| `knobs.features(chunk)` | E42 + early features + release_at of an unnormalised chunk | E47 |
| `knobs.build(lab, items, layer, feats)` | new knobs from any observations (Jacobian per obs, pinv of the mean) in seconds | rebuilt from 20 obs: cos 0.87-0.99 with the stored knobs |
| gripper knob = release lever | `vector(K, grip=-1.5)` | E44: opens on 100% of holding obs, 0.6 cm side effect (neuron #1855: 22-25 cm) |

## Self-distillation recipe (session 3, E50)
Run a purely internal controller (e.g. `dest_swap_kb.py`) with `--save-obs` on dev episodes, train a rank-8 expert q/v LoRA on its
successes (`KEEP_LABEL=1 tools/train_adapter.py <name> expert 300 <npz...>`), attach it alone (`programs/candidates/adapter.py`,
`STEER_ADAPTER=<name>`, `--n-action-steps 10`). spatial_swap 2: 6 successes -> 9/10 unseen eps (teacher 4/10); 2 successes -> 3/10
(swap 4); 1 -> 1/10 (swap 0, 5). The adapter memorises the new destination for that instruction (E52), it does not transfer to
other layouts. Works because every training action is the VLA's own (hybrid program-carry data gave 1/10 in session 1).


## Session 3 programs (programs/candidates/) and their evidence

| program | what | evidence |
|---|---|---|
| `dest_swap_kb.py` | internal swap controller: tracked offset -> E42 knobs (x, y; others held) while holding, integral feedback, gripper-knob release | spatial_swap 2 **held-out 18/30** (frozen 0/30) |
| `kbdistil_swap2.py` | adapter self-distilled from 6 kb successes, alone | spatial_swap 2 **held-out 28/30** |
| `kbdistil_all_swap5.py` | adapter from 10 self-generated successes (dev eps 0-19), alone | spatial_swap 5 **held-out 13/30** |
| `kbdistil_all_swap4_descend.py` | adapter (6 successes) + descend assist | spatial_swap 4 **held-out 10/30** |
| `adapter_ra.py` | adapter + assist fired when the hand stalls after the transport (ASSIST=release: gripper knob, gate = VLA's own plan does not count down; ASSIST=descend: z knob) | swap 4 dev: alone 0/10, release 2/10, descend 4/10 |
| `adapter_ra.py` options | COMPOSITE=<name> (apply a composite too), PHASE_GATE=1 (adapter on only after the grasp), RA_ADAPTER=none | closed-form edit + descend 3/10 dev; phase gate hurts (2/10 vs 6/10) |
| `closedform_swap2_descend.py`, `closedform_swap5_descend.py` | E71 training-free closed-form edit of expert L11 v_proj (composite) + descend assist | **held-out 7/30 (swap 2), 10/30 (swap 5)** |
| `swap_bank.py` | AdapterBank of the swap adapters retrieved per episode from VLM-L2 agentview-token activations (keys `adapters/bank_keys.pt`); trained layouts -> no adapter | retrieval 30/30; swap 2/4/5 5/5, 3/5, 3/5; trained layouts = frozen |
| `adapters/registry.json` + `auto.py` | verified self-distilled adapters used by the entry point for their suite:task | swap 2, swap 5 |
| `dest_swap_kb3.py` | kb + descend assist | swap 4 3/5, others no gain (x/y precision) |
| `dest_swap_mpc.py`, `dest_swap_v.py`, `dest_swap_vh.py`, `dest_swap_kb2.py` | model-predictive / executed-motion / hand-back / stall-feedback variants | negative or task-specific (JOURNAL 21:00-21:40) |
| `swap_pp.py` | full internal pick + place: reach knobs dosed by the tracked pick offset, then kb | goal_swap: grasps the moved object 21/25, 0/25 success (place tracking) |
| `open_knob_place.py` | goal_lan 3 composition: open drawer (VLA), pose reset, the VLA's own trained carry retargeted into the self-located drawer by the knobs | 0/25 (bowl lands on the drawer front: rim-grasp offset) |
| `dest_explore.py` | perception-free exploration of the internal destination (grid of knob offsets) | swap 1 0/20 (pick moved too) |
| `compose_lan_swap.py` | composition test: paraphrase (spatial_lan T) x swapped layout (spatial_swap T): canon rewrite + registered adapter | swap 5: **held-out 10/30** (each entry alone 0/10 dev) |
| `kbdistil_r3_swap5.py`, `kbdistil_r4_swap5.py`, `kbdistil_r3_swap4_descend.py` | iterated self-distillation rounds (students' own successes pooled) | swap 5 round 3 **held-out 18/30** (round 2 13/30); swap 4 round 3 10/30 (= round 2) |
| `dest_swap_kb_fixeddose.py`, `dest_swap_kb_always.py` | gating ablations of dest_swap_kb (fixed dose; always on + fixed dose) | dev 0/10 each vs 4/10; held-out requested |
| `swap_vel.py` | reach knobs + executed-motion (velocity) knobs for large moves; HYP=exchange (offsets from the reference only) | swap 1: 0/10 (no lift after off-memory grasps, drops) |
| `composite_apply.py` | apply a stored composite (`library/composites/`) | merged swap2+swap5 adapters: 1/10 (overshoot) |
| `kbdistil_swap2_one_k1a.py`, `_k1b.py` | adapters from ONE self-generated success | spatial_swap 2 **held-out 16/30, 19/30** |
| `adapter_min.py`, `kbdistil_swap2_L11.py` | layer-restricted adapters (E69); L11 q/v only = 18.6k params | dev 7/10 (full 9/10); held-out requested |
| `dest_swap_kb_alwaysfb.py` | ablation: lever always on with the same feedback | held-out 0/30 (2x2 with fixeddose 0/30, always 0/30, kb 18/30) |
| `ch4_adapter.py` | carry_handback4 + self-distilled adapter | swap 4 5/10 = ch4 alone 5/10 |
| `tools/relabel_distill.py` | E68: relabel hybrid carries with the VLA's own knob-steered chunks, then distil | swap 7 0/10 (raw hybrid data 4/10): negative |
| `dest_swap_kb_late.py` | kb with the lever only at the last 3 flow steps (E63 in closed loop) | held-out 15/30 (kb 18/30, n.s.) |
| `tools/curve.py` | held-out learning curve from INDEX.md -> notes/curve.md | 119/750 frozen -> 509/750 |
| `tools/panel.py panel2 <version>` | second dev panel (spatial_swap 4, 5, 9) | v056 = v080 = 8/15 |


## Evaluation tools

| tool | what |
|---|---|
| `tools/panel.py <version>` | fixed 16-task development panel (eps 0-4), each library version's own auto.py in an isolated copy; table in notes/panel.md (frozen 5/80, v033 35/80) |
| `knowledge/discoveries.md` | ledger: every intervention with the experiment that found it, method, data, cost, seed or not |

## Neuron facts
| neuron | effect | evidence |
|---|---|---|
| expert L4 #1855 | gripper switch: steer.lab.Neurons dose -1 -> no closing, +2 -> immediate closing (6/6 obs) | E28 |

## Negative results worth remembering (details in notes/JOURNAL.md)
- E25: deleting 'the' moves the first chunk as much as deleting a verb (2.6x noise): wordings are memorised patterns.
- E26: token-level representation familiarity predicts rewrite success only weakly (Spearman 0.34-0.46).
- E19: single-neuron / sparse pushes cannot write a word: the switch->turn correction needs >256 neurons at L1.
- E21: in spatial scenes the destination word is ignored (hard-wired plate spot): noun mixing cannot redirect spatial_swap.
- E03: seed-consistency of action chunks does not detect instructions the policy does not understand.
- E10: shifting the proprio state does not move the first-chunk reach backwards (saturation); virtual_frame on goal_swap 0/5.
- E12: pushing along linear-probe directions for the reach target (R2 0.9) moves the reach by <= 2 cm: read-outs, not levers.

## placemem.py: place memories (session 4)

| function | what | evidence |
|---|---|---|
| `placemem.plate_scores(F, keys)` | cosine of the policy's SigLIP disc features at each stored plate pixel to its key (T = trained spot, A, B) | E73b: 82/82 frames right on 17 layouts, incl. layouts never used for keys; unknown spots <= 0.59 |
| `placemem.plate_search(F, keys)` + `goal_xy(px)` | slide the mean plate key over the frame; backproject at z 0.95 = gripper place point | E76: right on trained, spot-A, swap 1, swap 3 frames; misses far spot B and the plate on the stove |
| `placemem.layout_key(ctx, obs)` + `best_cosine(k, keys)` | VLM-L2 un-pooled agentview key; nearest stored layout | E75: known layout >= 0.76 vs new <= 0.73; E83 scene gate: goal scenes <= 0.61, spatial leave-one-out >= 0.715 |
| programs `place_bank.py` / `place_bank2.py` / `place_bank5.py` | plate spot -> known-layout adapter or phase-gated place memory (+ lever toward the found plate; + spot-B memory and stall breaker in v5) | HELD-OUT: swap 8 23/30, swap 4 13/30, swap 0 9/30 (v2), trained spatial 8 no harm; xb_pm2 (= v5 B path) swap 7 19/30, swap 9 9/30 |
| `adapter_pg.py` (phase-gated adapter), `cf_pg.py` (phase-gated composite + lever) | switch an adapter / closed-form edit on after the lift | xs8_pg swap 8 22/30 held-out (ungated 1-2/10 dev); cf: weak (2/10) |
| stall breaker (in `place_bank5.py`) | executed-motion knobs (E49) when progress < 1.5 cm/chunk beyond 20 cm from the trained spot + executed-motion descent over the goal | E81b mechanism; teacher alone 1/30, its distilled students 19/30 (swap 7) |
| `cf_reach.py` (program) | COUNTERFACTUAL-SCENE REACH: the trained layout's agentview frame (same instruction, same chunk index; `references/reach_frames.npz`) for the first K reach chunks | E84; swap 1 grasps 0/10 -> 10/10 (K=6), swap 6 longer holds; harmful where the VLA's own grasp is fine (swap 8 7/10 -> 3-5/10) -> replay only with memories learned with it |
| `place_bank6.py` / `place_bank7.py` / `place_bank8.py` | v6: lever toward a KNOWN layout's stored success point (swap 4 dev 13/20 vs 8/20); v7: contrastive memories learned from use (spot C, E86); v8: consolidated entry (auto.py) = v7 + 5 cm descent radius + pmB3 + cf_reach for memory C | HELD-OUT v8: swap 0 11, 1 5, 2 26, 4 19, 5 15, 7 18, 8 16, 9 19 /30 (129/240); place_bank10 = v8 without the release lever (pending) |
| `lab/e85_closed_form_imitation.py` | closed-form (Gauss-Newton) edit of one matrix fitted to a teacher's EXECUTED motion | fits to 0.5 cm, sim 1/10 (negative vs adapters) |

## Session 5: meta-learning on new tasks (library/adapt.py)

| function / file | what | evidence |
|---|---|---|
| `skills.scene_key(frame)` + `skills.SkillIndex()` | 24x24 RGB key of the first agentview frame; index of the 40 trained instructions with keys from `skills/trained_first_frames.npz` (`tools/first_frames.py`) | E92: meta-train frames in trained scenes 0.95-0.99 to their scene, unseen scenes <= 0.82-0.90; threshold 0.93 |
| `skills.candidates(instr, key, index, extra)` | ranked plans for a new instruction: in-scene trained skills by goal-word coverage (SUPERSETS: the trained composite passes through the new goal), pairs as sequences, experience-store plans and learned adapters | E91: 8 tasks 0/10 -> 2/3-3/3 (moka pot on stove, turn on stove, cream cheese box in basket, white mug on plate, pudding right of plate, close the microwave, left moka pot, soup+butter as a 2-skill sequence) |
| `skills.normalise`, `skills.prune_oov` | dialect rules: lowercase, 'pick the' -> 'pick up the'; drop an unknown modifier between 'the' and a known word ('akita black bowl', 'red mug') | preview on meta-train: changes only spatial_task 0/2/4, libero_90 71/84, 10_task 6 |
| `seqprog.make(plan, adapters)` / `make_mux(plans, adapters)` / `write_program` / `write_mux` | skill-plan programs: a list of steps (instruction, or {instr, until: auto/lift/grasp/never, shift, assist: place}); switch on release/stall (auto) or after the lift; per-step adapter; mux = one simulator process screens several plans (episode i -> plan i mod n) | E91 sequences (10_task 1 2/3); lift-switch fires reliably (E95) but the second skill drops / misplaces the foreign object (0/24); place assist and frame shift: negative (E95) |
| `skills.cf_candidates(instr, key, index)` + seqprog step `cf` | COUNTERFACTUAL-LAYOUT arms: a trained layout's wording + its recorded frames for the first 6 chunks (references/reach_frames*.npz), one per in-scene recorded layout | E101: spatial_task 2 2/3 (plain 0/3), spatial_task 0 layout 1 2/2 vs others 0/16, spatial_task 4 0/6; adapt v4 |
| `tools/distil.py` | LoRA (rank 8, expert q/v, 300 steps) from successful episodes, optionally RELABELLED (--instr, or file.npz::label per file for pooled adapters) | E96: new instruction + relabelled adapter vs retrieved plan, eps 10-19: 47 9 vs 9, 72 9 vs 8, 10_task 8 6 vs 4 /10 (frozen 0-1); E97: it reads the instruction (moves only the new sentence and near variants) |
| `library/adapt.py` (v4b = v3 + counterfactual-layout arms, 2 eps each; `adapt_v1/v2/v3.py` kept) | the meta-learning inner loop: key -> candidates -> successive halving (posterior with retrieval-score prior) -> plan; distil >= 5 wins into a learned skill; experience store `skills/experience.jsonl` + `adapters/learned/` | HELD-OUT (20-29, vs frozen10): v3/v4b 82/130 vs 17/130 on 13 meta-train tasks (19 10, 20 10, 33 7, 47 7, 46 7, 72 10, 70 6, 10_task 8 9, spatial_task 0 10, spatial_task 2 6, 18/71/spatial_task 4 0); table in notes/SUMMARY.md |

## Session 7: weight-space programming (appended units, task paths, proprio circuit)
| function / file | what | evidence |
|---|---|---|
| `wcircuit.Circuit` (`unit`, `ramp`, `attached`, `install`, `save/load`), `const_row` | APPENDED SwiGLU units in any MLP (the 2048 original units untouched): a unit pair with opposite up rows and gates offset by T = a clipped ramp switch; bias through a near-constant row (CV 3-7%). `install(ctx)` patches the MLP's `_modules` (ctx.patch of a submodule would delete it on restore) | E124, E125 |
| `taskpath.TaskPath` (`detect`, `fit(protect=...)`, `protect_examples`, `circuits`, `gate_values`), `build_bank`, `capture_x` | DEDICATED TASK PATH: closed-form gates (instruction-in-scene detector vs minimal-pair instructions on the same frames + library/old-task frames) at expert L3/7/11, up/write pairs fitted to one demo through the gates, protect loss = frozen chunks on hard negatives and old tasks | E125b: 72% of the one-demo LoRA's offline gain, minimal-pair leaks <= +0.03 (unprotected +0.14); 51,840 numbers |
| `tools/compile_taskpath.py`, `library/adapt_taskpath.py`, `programs/templates/circuit_program.py` | one demo -> task-path circuits -> a program that only loads them | sim: outputs/adapt/s7_taskpath |
| `programs/candidates/with_circuit.py` | env CIRCUITS (+ optional BASE program): load circuit files into the network for an episode | descent circuit tests |
| `library/edits/descent_circuit_L4_*.pt` | 2 appended units at expert L4: 'holding over the plate' (image-based, AUC 0.93) -> closed-form z knob | E124 offline: hover P(descend) 0.24 -> 0.55; sim with dest_swap_kb 4/10 (= kb): swap failures are xy misalignments |
| `library/edits/proprio_xy_P.pt` | directions of the state token's K/V (expert L1, L3 inputs) moved by eef x/y | E122: subtracting them makes hovering worse |
| `programs/candidates/reanchor.py` | re-anchor the 3-head proprio circuit by -J.delta while holding | 0/10 swap 2: the anchor bends ~10 cm, saturates |
