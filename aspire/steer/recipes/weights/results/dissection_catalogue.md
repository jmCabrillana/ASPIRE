# SmolVLA weight-edit primitives: catalogue after the first dissection round (22 Dec 2026)

Three Opus lenses, 3.5 h each, one shared sandboxed GPU queue (no resource-guard event). Sources: lens_*/DONE.md, lens_*/primitives/*.md,
shared/REGISTER.md (100 lines). Code: weightlib/primitives/ (11 CPU tests pass). Numbers are the agents' claims (offline unless
"sim"); development episodes only; the operator ran the unit tests and read the census table, nothing else was re-run.
Status: PRIMITIVE = reused in >= 3 situations with only parameters changed, beats matched controls; CASE = worked once or offline only.

## Primitives

| primitive | site, construction | what it does (reuse evidence) | closed loop | status |
|---|---|---|---|---|
| write.axis_write(axis, amount, layer) | 2 appended bias-free SwiGLU units/axis, expert L0/L4/L15; write col = min-norm inverse of measured Jacobian | planned x/y/z/rz shift, gain .93-1.03, cross-talk <= .03; unseen tasks .94-.97; random col <= .09 | executes predicted shift (+.05-.11 vs +.063) | PRIMITIVE |
| write.when_write / when_last(cond) | gate = fitted reader (suite, phase) x last-flow-step indicator, SwiGLU product = AND | on .97-.99, off .003; known tasks .02; random gate .22/.19 | gate-off task kept 4/4 | PRIMITIVE (readers fitted) |
| write.axis_gain / plan_affine(M, b) | same units, up row reads the plan | slope .38-.49 at alpha .5 (R2 .92-.99, 6 axes); 30 deg rotation -> 27.5 (26.5 unseen) | speed x.5 executed .48-.59x | PRIMITIVE |
| write.chunk_write | same, token-range | tokens 0-9 full shift, 10-49 11% | - | CASE |
| route.query_clock(delta) | rotate expert q_proj at the 8 odd (cross-attn) layers by the model's own rotary angles; data-free, exact inverse | shifts the 50-step plan in time; pure-shift explains 84-98%, all 4 suites/phases; random: no shift | +3: same success, ~10% faster on 3 tasks; +-6 and long task cost success | PRIMITIVE (|delta| <= 3) |
| route.redirect(A->B) | closed-form k/v edit from one frame | expert reads word A as B: .60-.83 of gap on 5 object pairs; drift .002-.011; 5 KV groups keep half at 1/15 drift | butter->milk: hovers, no grasp | PRIMITIVE offline, CASE in sim |
| route.register_write / route_transport | k/v of state token (+ aligned words) over ~10 frames | rewording recovery median .31-.45 / >= 50% on 12/24 | 1/10 = random | CASE (offline only) |
| route.phase_shift(alignment) | rotary phase on k_proj | census: median 9%, >= 50% on 5/24; oracle 6-11% | (wp2_a80: 10/30 held-out on lan 4) | CASE STUDY (pre-registered verdict) |
| lesion.scale_units / scale_heads | gain on named unit/head sets | 5 sets x 4 suites x 4 phases, random same-size .001-.005; atlas predicts direction (cos .63-.99) | dials replanned away | PRIMITIVE offline |
| lesion.speed_dial | 16 units, mostly expert L0 (incl. 587, 1034, labelled "grip"/"x,y leaders" before) | planned speed -.45..+.73 std over gain 0-3, all suites/phases | no change in sim | PRIMITIVE offline |
| lesion.release_dial | expert L1 head 12 (+3 heads) | first gripper-open 10.5 -> 3.3 -> 1.2 steps, gain 0 -> 3 | no change in sim | PRIMITIVE offline |

## Structure found (not primitives)
- Flow ERASES early writes: a push at flow step k survives .06 (k=0) ... .48 (k=8), .99 (k=9). Destination is late because early content is wiped.
- Keystone = attention sink on "the": VLM L3 unit 962 fires ~300 on every " the"; 2 of its weights carry the whole lesion; from L4 33-39% of
  VLM attention lands there. Zeroing it: goal 1 10/10 -> 1/10, spatial 0 9/10 -> 5/10 (random unit 9-10/10). Reworded instructions drop
  "the" (7 of 8): about a third of the rewording gap is the missing sink. Sink transplant / amplification as a fix: refuted.
- Double dissociation: top 16 writer units break goal 1 (1/6) but spare spatial 0 (6/6); top 8 heads the reverse.
- State token = instruction register (72-78% of a rewording's effect); the 8 cross-attn layers carry 85-100% of the instruction effect;
  image tokens 0%. Single KV groups can carry a whole effect (expert L7 g4: .79). No attention sinks in the expert (< 16%).
- Clocks: flow step readable everywhere (separable only at L0/L4); chunk position readable; no episode clock. Padded action dim 31 is a
  silent register across flow steps (analysis only).
- Composition: axis_write + query_clock in one checkpoint add with 9% residual. Summing many rewording edits blows up drift (.84 for 8).

## Refuted / cautions
- Offline recovery does not predict closed-loop repair (3 clear failures). Single dials (speed, release) are replanned away at 10-step cadence.
- Rescaling atlas in-range writers != additive push (wrong sign). Early nudges toward another goal do not switch mode.
- wp2_a80 re-run on libero_10_lan 4 eps 0-9: 4/10 (lesion lens) vs 8/10 reported; development draws so far 8,4,5,5,4.

## Next (proposed by the lenses)
1. Phase-gated query_clock (when_last gate x query_clock): advance during reach/transport, slow near contact.
2. when_last(task key) + plan_affine as the output stage of a real correction (lan 4 planned y error 38 mm), retention checked.
3. Lesion titration (gain .25-.75 on the 16-unit / 8-head sets) for a dial that survives closed loop; dials under 2-step replanning.

# Round 2 (23 Dec, 00:06-03:36): composing primitives in CLOSED LOOP (>= 10 dev episodes, frozen + same-size random, all draws)
16 CPU tests pass (weightlib/primitives/). Main lesson: precise offline tools, but no task was repaired.

| primitive / composition | closed-loop result | status |
|---|---|---|
| dial.speed = axis_gain xyz, expert L0, last flow step (gain .5/.75/1.25/1.5) | executed pace matches offline within +-.05 at .75/1.25 on 3 short tasks; success kept at .75-1.25 on goal 1/spatial 0, falls at .5 and on object 0; random control wrecks tasks; known task libero_10 4: 5/10 -> 3/10 (.75), 0/10 (1.25) | PRIMITIVE for pace on short tasks; needs a gate |
| clock.shift_write(L=3, free-space gate) | faster on 3 tasks (74 vs 81, 78 vs 87, 210 vs 222 steps), success 9/10, 8/10, 3/10, 8/10 vs frozen 10, 10, 3, 9; L=6 harmful; no random at L=3 | CASE |
| clock.phase_speed / dial.when_speed (phase-gated speed) | speed-up refuted (overshoot between replans); slow-in-reach on spatial 0: .77 before grasp, 1.00 after, 7/10, no random gate | CASE |
| release dial E1h12 x3 (eager) | early openings 5, 5, 4 of 10 at cadence 2/10/50 vs frozen 2, 0, 0 | survives; delay (gain 0) erased everywhere |
| repair: redirect + state register at 2-4x | object named by new word delivered 4/10 and 5/10 (0/40 at 1x); dose narrow, pair-specific; random control in queue (see below) | CASE |
| repair: a80 + query_clock(-2) / axis_gain / random units on libero_10_lan 4 | 5, 5, 4 vs a80 4, 4, 5 (repeats nearly identical: not independent draws); trained-wording known task 5 -> 2/10 | no repair |

## Rules learned
- Survival rule (dial lens): only what reaches the executed part of the plan counts. Arm actions are rates (deltas) and the loop barely
  corrects them (constant +5 cm y write -> 3.9 cm after 5 chunks); the gripper reads only the command's sign (grip offsets +-.6 exactly null).
  Replanning cadence (2/10/50) did NOT erase dials: round-1 dials were just small. Full lesions are AMPLIFIED by the loop.
- Asymmetry: a weight edit can bring forward an irreversible event (eager release) but cannot postpone a state-triggered one (delayed release).
- Slowing only the hand breaks grasps (gripper keeps the plan's schedule); a speed edit must re-time the whole plan.
- Where the hand goes is mostly the SCENE: every libero_object target sits in one of two trained spots; the word moves the grasp 40-50%
  at most (even an exact word swap). Redirect = faithful word read, but the reach follows the image.
- query_clock's time is read only at expert L1/L3/L5, frequency pairs 4-15, mostly flow steps 5-9 (L7-15: lag 0). Expert input_layernorm
  weights are all exactly 1. Gating query_clock from the residual is impossible at reasonable norm (needed write 1.25x the residual).
- Titration: success is a soft cliff, pace is graded. The libero_10_lan 4 rim release is neither timing nor hand position (visual).

## Corrections to round 1
- query_clock(+3) on libero_10 4: 6/10 vs frozen 3/10 in the same batch (round 1's loss does not reproduce); frozen alone varies 3-6/10
  across episode blocks: n=10 cannot resolve +-2 there. Round-1 lesion kill rates (1/6) were optimistic (titration 4/10 at gain 0).
- The 38 mm planned y error belongs to the moved-object task, not libero_10_lan 4.

## Next (proposed)
- Gated speed (task or phase gate x dial.speed) on libero_10 4 + 3 short tasks with the random gate (lens_dial/ckpt/reachr50.pt built).
- Minimal query_clock (E1/E3/E5, pairs 4-15, ~7x fewer entries) + per-head scan (lens_clock/jobs/job3_analysis.py, never run).
- Retarget: random controls + second draw, other pairs, offline-predicted dose; or a word-gated VISUAL edit (the image sets the reach).
- Retarget random control (job 022324_32382, 03:08-03:11): same-norm random edits leave the scene's ORIGINAL task intact (libero_object 7: 9/10,
  libero_object 1: 10/10), i.e. random edits do not retarget; the edit's 4/10 and 5/10 deliveries of the newly named object are specific.
  Known-task check for the alpha-4 edit: libero_object 0 8/10, libero_10 4 3/10 (frozen ranges 8-10/10 and 3-6/10). Still one draw per pair.
