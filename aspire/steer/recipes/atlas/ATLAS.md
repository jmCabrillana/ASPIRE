# SmolVLA atlas (seed, 2026-12-22)

A map from places in the frozen SmolVLA (`lerobot/smolvla_libero`) to what they read or do to the action. Each entry names the place, what writing
or reading it does, its measured size, and its source. Measured entries come from `measure_knobs.py` and `neuron_map.py` on 40 saved LIBERO
observations (frozen model, fixed flow noise). Recorded entries are copied from earlier cards and are NOT re-measured here.

Places, in data order: inputs (image patches, state token) -> SmolVLM layers 0-15 (prefix keys/values) -> action expert layers 0-15
(self-attention among the 50 action tokens, cross-attention to the prefix on odd layers, MLP with 2048 neurons) -> velocity -> 10 flow steps.

## 1. Action knobs: one direction per hand feature (measured, 72 entries)

Command = 3 cm for x, y, z; 0.3 for rotations; 0.5 for the gripper; 0.05 for speed. Gain = achieved / commanded (1 = exact).
Cross-talk = largest change of another feature, in its own command units. Random = gain of a random direction with the same norm.
Neurons for 90% = how many of the 2048 MLP neurons carry 90% of the knob when written as the least-norm neuron activation pattern.

| layer | phase | x | y | z | rx | ry | rz | grip | speed | worst cross-talk | random (max) | neurons for 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | reach | 0.97 | 0.99 | 0.97 | 0.93 | 0.89 | 0.91 | 0.91 | 0.96 | 0.89 (z) | 0.07 | 875-912 |
| 0 | transport | 0.95 | 0.97 | 0.97 | 0.84 | 0.91 | 0.95 | 0.78 | 0.94 | 0.31 (x) | 0.04 | 876-926 |
| 0 | prerelease | 0.98 | 0.96 | 0.75 | 0.66 | 0.69 | 0.87 | 0.93 | 0.64 | 0.79 (x) | 0.06 | 881-921 |
| 4 | reach | 0.96 | 0.98 | 0.96 | 0.87 | 0.82 | 0.84 | 1.13 | 0.91 | 0.86 (z) | 0.07 | 878-920 |
| 4 | transport | 0.94 | 0.97 | 0.93 | 0.79 | 0.87 | 0.89 | 0.81 | 0.89 | 0.30 (x) | 0.08 | 895-932 |
| 4 | prerelease | 0.94 | 0.93 | 0.69 | 0.54 | 0.55 | 0.76 | 0.96 | 0.52 | 0.69 (x) | 0.06 | 895-921 |
| 8 | reach | 0.97 | 0.97 | 0.97 | 0.88 | 0.81 | 0.82 | 1.22 | 0.94 | 0.91 (z) | 0.09 | 882-931 |
| 8 | transport | 0.94 | 0.97 | 0.93 | 0.82 | 0.90 | 0.89 | 1.04 | 0.88 | 0.29 (x) | 0.09 | 882-933 |
| 8 | prerelease | 0.95 | 0.97 | 0.71 | 0.62 | 0.59 | 0.75 | 1.08 | 0.49 | 0.66 (x) | 0.05 | 876-918 |

Writing only the top 16 / 64 / 256 neurons of the least-norm pattern keeps 8% / 22% / 52% of the effect (mean over 72).
So in that pattern the knobs are DENSE. The x and z knobs move other features by up to 0.9 command units here, more than the < 0.1 recorded in R03
(different observation set: libero_spatial starts); y, rotations and speed stay clean. Prerelease knobs are weaker (rx, ry, speed 0.5-0.7).

## 2. Sparse neuron sets (measured, expert layer 0, reach phase)

Each neuron's signature = how one unit of its activation moves the 8 features. Orthogonal matching pursuit picks the fewest neurons that move one
feature and hold the others; verified by a forward pass. 'Push' = the largest activation needed, in multiples of that neuron's normal size (RMS).

| feature | 4 neurons | gain | cross-talk | push (x RMS) | 32 neurons: gain | cross-talk | push (x RMS) |
|---|---|---|---|---|---|---|---|
| x | 1615, 402, 586, 601 | 0.96 | 0.23 | 68 | 0.97 | 0.43 | 43 |
| y | 1604, 961, 1178, 428 | 0.93 | 0.09 | 415 | 0.98 | 0.20 | 104 |
| z | 324, 591, 388, 1165 | 0.96 | 0.60 | 283 | 0.96 | 0.86 | 43 |
| rx | 1146, 1896, 1843, 1269 | 0.50 | 0.93 | 281 | 0.72 | 0.34 | 150 |
| ry | 1046, 1349, 54, 939 | 0.99 | 0.48 | 574 | 0.96 | 0.08 | 98 |
| rz | 495, 216, 379, 442 | 1.21 | 1.06 | 229 | 1.03 | 0.15 | 50 |
| grip | 442, 481, 1390, 105 | 0.68 | 3.18 | 283 | 0.79 | 0.57 | 112 |
| speed | 636, 536, 495, 1734 | 0.92 | 0.12 | 110 | 1.03 | 0.08 | 33 |

Reading: a handful of named neurons CAN move each translation, rz and speed, but only when driven 30-570 times beyond their normal size.
rx and the gripper do not separate cleanly. Open problem for discovery: sparse AND in-range neuron sets (constrain the push, search jointly, other layers).

## 3. Other places (recorded from earlier cards, not re-measured)

| entry | kind | place | what it does | evidence | source |
|---|---|---|---|---|---|
| edit.word_swap.VLM_L1 | edit (rank-k MLP) | VLM layer 1 MLP, the new word's token | maps a new word's key to a known word's value: 'place' read as 'put' | 29/30 vs 1 (held-out) | R07 |
| read.hand_xy.expert_L4 | read (linear rows) | expert layer 4 MLP input | hand x/y position to ~1 cm; 'holding'; 'over the plate' | readout error ~1 cm (held-out layouts) | R10, facts |
| read.plate_position | read (negative) | expert MLP inputs | plate position / hand-to-plate vector are NOT linearly readable | - | facts, negatives |
| circuit.p_controller.expert_L4 | appended neurons (6 SwiGLU units) | expert layer 4 MLP, units 2048-2053 (appended) | lever ramp(gate.x)*P@delta + feedback ramp(gate_fb.x)*K*(goal-read.x): a P-controller | 18/30 vs program 16, frozen 0 | R10 |
| heads.proprio_anchor | KV heads | expert L1 KV group 3; L3 groups 1 and 3 (proprio token) | anchor the descent near the memorised point; re-anchoring bends the carry 6-10 cm, then saturates | 0/10 as a repair (anchor, not a failure feature) | facts, negatives |
| vote.place.picture_and_sentence | attention contributions | expert cross-attention, odd layers; agentview segment vs instruction+state segment; DCT modes 0-2 over the 50 action tokens (L13 carries .99) | place = picture memory + sentence memory (additive, interaction 2%) | picture x0, sentence x2: 27/30 vs 0; no transfer | R19 |
| slot.destination_word | cross-attention read | expert cross-attention (odd layers) to the instruction's destination word; self-attention layers: no effect | reading word X as a trained partner sends the reach there (7/7, 2.6 cm) | with servo 26/30 vs 0 | R14 |
| flow.late_steps | timing | flow steps 6-10 of 10 | the destination is decided in the last 3-5 flow steps (KV swap 94%, knob 83-96%) | - | facts |
| read.destination.expert_L11 | cross-attention read | expert L11 cross-attention to the instruction KV (among the largest) | re-reads the destination from the instruction; not stored in the expert MLP (patching L0/L4/L8 MLP: 0%) | - | facts |
| clock.positions | position-id shift | action-token position ids, flow steps 5-9, +35 | executes the plan's later part: the hand opens (release) | clock off: 6/10 vs 9/10 (dev) | R20 |
| knob.clock.L0 | write (direction) | expert layer 0 MLP output | features x, y, z, clock (E48) | not re-measured | E48 |
| key.route.VLM_L2 | read (key) | VLM layer 2, language + agentview tokens | task key used to switch adapters on only for their own task | 33/60 vs 1, old tasks kept | R08 |

Files: `measured/` (per-entry JSON, neuron signatures and RMS as .npy), `recorded.json`. Rebuild: `python build_atlas.py`.

## Entries from this run (ATLAS run 2026-12-22, explorer)

Open problem 1 (sparse AND in-range) is answered: the in-range writers are in the LATE expert layers (L12-L15), which the seed
search (layer 0 only, unbounded push) never looked at. Method: exact first-order signatures of all 16 x 2048 expert MLP neurons and
16 x 15 expert heads on the 8 chunk features (autograd through the 10 flow steps, `tools/sig_all.py`), scored per 1-RMS push; a
bounded matching pursuit (each neuron |push| <= 4 RMS, heads gain 0x-3x) across all layers at once; bounded least-squares refit
(`tools/inrange_search.py`). Every set is re-measured by forward passes on observations NOT used by the search, with controls:
random unit sets of the same size and push (5 draws, max reported), flipped sign, shuffled units (same layers, same push).
"Push" = added activation / that neuron's RMS; "natural max" = that neuron's own largest |activation| on the eval observations, in RMS.
Neurons are written `L<layer>.<index>` (expert MLP, additive on the down_proj input, all 50 action tokens, all 10 flow steps).

### A. In-range sparse writers, chunk features (measured; n10 eval split, 81 observations, libero_spatial starts)

| id | units (sign) | push (x RMS) | natural max (x RMS) | gain | cross-talk | flip | random max (ratio) | shuffled | status |
|---|---|---|---|---|---|---|---|---|---|
| write.inrange.y.k4 | L15.717+, L14.937+, L1.1685+, L14.1927- | 4 | 3.2-6.8 | 0.92 | 0.05 | -0.94 | 0.021 (44x) | 0.07 | measured |
| write.inrange.x.k4 | L12.1493+, L14.836-, L12.1093-, L15.437- | 4 | 4.4-5.8 | 0.83 (8 neurons: 0.97) | 0.08 | -0.84 | 0.043 (19x) | 0.06 | measured |
| write.inrange.z.k4 | L15.196-, L0.723+, L15.608+, L0.973+0.39 | 4 | 2.1-7.4 | 0.91 | 0.40 (speed) | -0.89 | 0.046 (20x) | -0.08 | measured |
| write.inrange.rz.k8 | L15.654-, L15.13-, L15.1890-, L15.489+, L15.123+, L15.516+, L15.491-, L13.910- | 4 | 3.7-6.1 | 0.91 | 0.06 | -0.91 | 0.025 (36x) | 0.05 | measured |
| write.inrange.ry.k8 | L13.1160-, L14.625-, L15.1261-, L14.917-, L14.1628+, L12.1093+, L15.592-, L15.29+ | 4 | 4.4-8.1 | 0.74 | 0.10 | -0.74 | 0.018 (41x) | 0.03 | measured |
| write.inrange.rx.k8 | L14.1676+, L14.205+, L13.1331+, L13.912-, L0.1811-, L15.1000+, L12.1093-, L0.801- | 4 | 1.8-7.8 | 0.46 (weak) | 0.11 | -0.48 | 0.009 (52x) | 0.01 | measured |
| write.inrange.speed.k4 | L0.973+, L0.1137-, L0.545-, L15.654-0.66 | 4 | 2.1-6.1 | 1.01 | 0.07 | -1.24 | 0.031 (33x) | 0.00 | measured |

Compare section 2 (seed, layer 0): the same features needed 68-574x RMS for 4 neurons. With the push bounded at 4x RMS (inside or
near each neuron's own range; the L0 neurons of the speed and z sets peak at 2.1-2.8 RMS, so 4 RMS is up to ~2x beyond theirs),
4 neurons move x, y, z and speed by ~1 command unit (3 cm / 0.05) and 8 neurons move rz and ry; every observation moves the same way
(consistency 0.98-1.0). Heads as gain knobs (0x-3x) are weaker and much less specific (random head sets reach 0.1-1.2; consistency
0.6-0.9): in this model the in-range writers are MLP neurons of L12-L15, not heads.

Scene transfer (`tools/crossdomain.py`): the same sets, same pushes (spatial-scene RMS), applied unchanged to 84 frozen object_swap/5
chunks (floor scene, other objects): x 0.83 -> 0.83, y 0.92 -> 0.90, z 0.91 -> 1.10, rz 0.91 -> 1.01, ry 0.74 -> 0.74, rx 0.46 -> 0.40
(random <= 0.06). The late-layer writers are a property of the network, not of the scene. The L0 speed set does NOT transfer
(1.01 -> 0.24): early-layer writers are scene-dependent.

### B. Map: where the writers live (measured, first order, `measured/sig_all.npz`)

map.writer_depth.expert: summed |effect| on x per 1-RMS push, by expert layer: L0 4.5, L1-L9 2.2-3.6, L10 4.0, L11 4.8, L12 6.1,
L13 7.6, L14 8.1, L15 8.3. Translation (x, y, z), ry and rz writers: L12-L15 (purity 0.9+ for the top neurons). Speed and
gripper writers: L0-L1. rx: weak everywhere, best in L13-L14.

### C. Gripper and rx (open problem 2; measured, `tools/grip_decision.py`, 1044 saved chunks, 164 "decision" chunks where the predicted gripper switches within the first 10 steps; eval = the other half of the files, 65 decision + 60 saturated chunks)

| id | units | push | gain on decision chunks | gain on saturated chunks | cross-talk | random max | shuffled | status |
|---|---|---|---|---|---|---|---|---|
| write.inrange.grip.k16 | L0.1353+, L0.1061-, L0.1159+, L0.1564+, L0.1595-, L13.562-, L1.1091-, L8.1313+, L0.1379-, L15.1380+, L3.576-, L13.1484+, L12.977+, L1.834+, L14.1082+, L0.1540- | 4 RMS | 0.39 (= 0.19 grip action) | 0.36 | 0.07 | 0.021 (18x) | 0.002 | measured |
| write.grip.heads.decision.k4 | heads L10.5 x3, L0.13 x3, L11.6 x3, L13.10 off | gain 0x-3x | 0.59 | 0.21 | 0.22 (speed) | 0.13 (4.4x, below the 5x bar) | 0.01 | measured, fails (a) narrowly |

Answer to problem 2: gripper and rx DO separate, by depth. The gripper's in-range neuron writers are in expert L0-L1 and the rx
writers in L13-L14; the 16-neuron grip set moves rx by < 0.04 and the 8-neuron rx set moves the gripper by 0.01. But no small
neuron set switches the gripper in range: it is a saturated two-mode output, and the neuron writers act equally (weakly) on decision
and saturated chunks (hypothesis "neurons act only near the decision" refuted). Heads behave differently: 4 heads at 0x-3x gain act
almost 3x more on decision chunks than on saturated ones: a phase-gated gripper writer (WHEN is built in).

### D. Readers (open problem 3, measured, `tools/readers.py`)

read.holding.expert_L3-L5: single expert neurons that read "holding" (finger gap 4-34 mm, from proprioception) with eval AUROC
L3.741 0.85, L5.861 0.86, L5.1797 0.83, L8.1555 0.82 (494 eval chunks; a random neuron's |AUROC-0.5| p95 = 0.21, i.e. 0.71;
labels shuffled within each file: 0.41-0.57). Not yet paired with a writer in closed loop: the natural pair is
read.holding x write.grip.heads.decision (a WHEN x WHAT circuit for R10).

### E. Final test: libero_object_swap task 5 from atlas entries only (closed-loop and held-out)

Actuator = three in-range neuron sets refit on frozen object_swap/5 development observations (eps 0-5; 84 search / 84 eval chunks;
features = displacement over the first 10 steps, 3 cm per unit):

| id | units | gain at 4 RMS | cross-talk (not speed) | random max | flip | shuffled | natural max |
|---|---|---|---|---|---|---|---|
| write.inrange.x10.swapfloor.k16 | 16 neurons, L0/L1/L12-L15 (list in new_entries.json) | 0.53 | 0.10 | 0.011 | -0.49 | -0.01 | 2.3-6.3 |
| write.inrange.y10.swapfloor.k16 | 16 neurons | 0.64 | 0.12 | 0.018 | -0.63 | 0.01 | 2.0-12.2 |
| write.inrange.z10.swapfloor.k16 | 16 neurons | 0.72 | 0.17 | 0.036 | -0.57 | 0.03 | 1.8-9.1 |
| (32-neuron versions, same file pattern _k32) | 32 neurons per axis | 0.86 / 1.02 / 1.16 | <= 0.21 | < 0.04 | -0.80..-1.04 | < 0.04 | - |

Program `library/programs/candidates/atlas_reach.py`: general_reach's perception and phase logic (camera object finder, wrist
centring, phase rules), with the actuator REPLACED by these 48 named neurons (a 3x3 solve removes their cross-talk; push clipped at
6 RMS), plus two listed atlas entries for belief: heads.proprio_anchor (proprio token re-anchored to the object's trained frame) and
vote.place (agentview vote muted while reaching). Every executed action is the VLA's own output.

| run | episodes | success |
|---|---|---|
| frozen | dev 0-5 | 0/6 |
| atlas_reach, 16 neurons/axis, <= 6 RMS | dev 6-15 | 10/10 |
| same, actuator off (belief entries only) | dev 6-15 | 0/10 |
| same, wrong sign | dev 6-10 | 0/5 |
| same, shuffled units (same layers, same push) | dev 6-10 | 0/5 |
| 16 neurons/axis, <= 4 RMS | dev 6-15 | 6/10 |
| 32 neurons/axis, <= 4 RMS, joint clipping | dev 6-15 | 7/10 (z saturates and shrinks x, y) |
| 32 neurons/axis, <= 4 RMS, per-axis clipping (`atlas_reach_k32p4b.py`) | dev 6-15 | 9/10 |
| **atlas_reach_k32p4b (held-out, driver): strictly <= 4 RMS per set** | **20-49** | **24/30 vs frozen 0/30, PROMOTED** |
| 12 neurons in all: x.k4, y.k4, z.k4 of table A (spatial scene, unchanged), <= 6 RMS (`atlas_reach_k4.py`) | dev 6-15 | 3/10 (reaches and grasps mostly; drops or stalls: too little authority) |
| **atlas_reach (held-out, driver)** | **20-49** | **29/30 vs frozen 0/30, PROMOTED** |
| atlas_reach unchanged on object_swap task 0 (alphabet soup) / task 3 (bbq sauce) | dev 0-4 | 5/5 / 5/5 (frozen swap tasks: 0.0 per the brief; not re-run here) |

Reproduce (from the run folder, `source env.sh` first):
- signatures: `.venv/bin/python library/atlas/tools/sig_all.py`; sets A: `.venv/bin/python library/atlas/tools/inrange_search.py 4 mlp,head 4,8`
- natural ranges: `cd library/atlas/tools && ../../../.venv/bin/python natural_n10.py`; C: `... grip_decision.py 4`; D: `.venv/bin/python library/atlas/tools/readers.py`
- E: record `scripts/run_program.py --program none --suite libero_object_swap --task 5 --episodes 0-5 --save-obs --out outputs/programs/frozen/libero_object_swap__5`,
  then `SIG_REC=$PWD/outputs/programs/frozen/libero_object_swap__5 SIG_FEATS=early SIG_TAG=_swap5early SIG_ALLCHUNKS=1 ONLY=x,y,z,grip` with
  `sig_all.py` and `inrange_search.py 4 mlp 4,8,16`, then `library/atlas/tools/build_actuator.py library/atlas/measured/inrange_swap5early_B4_mlp_k4-8-16.json 16 x,y,z actuator.json`,
  then `scripts/run_program.py --program library/programs/candidates/atlas_reach.py --suite libero_object_swap --task 5 --episodes 6-15`.
- entries JSON: `.venv/bin/python library/atlas/tools/write_entries.py` -> `library/atlas/new_entries.json`.
