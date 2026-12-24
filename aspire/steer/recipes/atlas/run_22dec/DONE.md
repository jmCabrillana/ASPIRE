# ATLAS run: DONE (explorer, 2026-12-22)

Main result: open problem 1 (sparse AND in-range) is solved for translation and wrist rotations. The in-range writers sit in
expert layers L12-L15, which the seed search (layer 0 only, push not bounded) never looked at. Four named neurons, each pushed 4x
its RMS (inside or near its own natural range of 2-8 RMS), move the chunk endpoint by about 3 cm in y, x or z. Eight neurons do the
same for rz and ry. Every set beats a random set of the same size and push by 19-52x. Flipping the sign reverses the effect, and
shuffling the units removes it. These sets keep their gain on a scene they were not found on. A repair built only from atlas
entries solves libero_object_swap task 5 held-out: 29/30 vs frozen 0/30. A strictly in-range version gets 24/30.

## Entries added (library/atlas/new_entries.json, 16; ATLAS.md "## Entries from this run")
Push is the added activation divided by the neuron's RMS. Controls are random / flip / shuffle at the same size and push.
Measured on observations the search did not use (81 n10 chunks, or 84 object_swap chunks).
- write.inrange.y.k4: L15.717+, L14.937+, L1.1685+, L14.1927-. Gain 0.92 (3 cm = 1), cross-talk 0.05, push 4. Random 0.021 (44x), flip -0.94, shuffle 0.07. Floor scene 0.90. Status: measured.
- write.inrange.x.k4: L12.1493+, L14.836-, L12.1093-, L15.437-. Gain 0.83 (0.97 with 8 neurons), cross-talk 0.08, push 4. Random 0.043 (19x), flip -0.84. Floor scene 0.83. Status: measured.
- write.inrange.z.k4: L15.196-, L0.723+, L15.608+, L0.973+. Gain 0.91, cross-talk 0.40 (on speed), push 4. Random 0.046 (20x), flip -0.89. Floor scene 1.10. Status: measured.
- write.inrange.rz.k8: 7 neurons in L15 + L13.910. Gain 0.91, cross-talk 0.06, push 4. Random 36x, flip -0.91. Floor scene 1.01. Status: measured.
- write.inrange.ry.k8: L12-L15. Gain 0.74, cross-talk 0.10, push 4. Random 41x, flip -0.74. Floor scene 0.74. Status: measured.
- write.inrange.rx.k8: L13-L14 plus others. Gain 0.46 (weak but clean), cross-talk 0.11, push 4. Random 52x, flip -0.48. Status: measured.
- write.inrange.speed.k4: 3 neurons in L0 + L15.654. Gain 1.01, push 4. Random 33x, flip -1.24. Does NOT transfer to the floor scene (0.24). Status: measured.
- write.inrange.{x10,y10,z10}.swapfloor.k16: 16 neurons per axis, refit on object_swap/5 frozen dev chunks. Gain 0.53 / 0.64 / 0.72 per 3 cm over 10 steps, push 4, natural max 1.8-12 RMS. Random 20-48x, flip reverses, shuffle <= 0.03. This is the final-test actuator. Status: held-out (29/30).
- write.inrange.xyz10.swapfloor.k32: 32 neurons per axis. Gain 0.86 / 1.02 / 1.16, push 4. Status: held-out (24/30, strictly in-range program).
- write.inrange.grip.k16: 9 of 16 neurons in L0-L1. Gain 0.39 (= 0.19 gripper action), cross-talk 0.07, push 4. Random 18x. Same gain on decision and saturated chunks. Status: measured.
- write.grip.heads.decision.k4: heads L10.5, L0.13 and L11.6 at x3, L13.10 off. Grip +0.59 on decision chunks vs +0.21 on saturated chunks: a phase-gated writer. Random 4.4x, which is below the 5x bar. Status: measured, fails criterion (a) narrowly.
- read.holding.expert_L3-L5: single neurons L3.741 (AUROC 0.85), L5.861 (0.86), L5.1797 (0.83) and L8.1555 (0.82) read "holding" on eval files. A random neuron reaches 0.71 at p95; shuffled labels give 0.41-0.57. Status: measured.
- map.writer_depth.expert: per-RMS write strength by layer. Translation, ry and rz writers peak in L12-L15. Speed and gripper writers are in L0-L1. Status: measured.
- trade.units_vs_push.final_test, in closed loop on dev eps 6-15:
  - 12 neurons at <= 6 RMS: 3/10
  - 48 neurons at <= 4 RMS: 6/10
  - 48 neurons at <= 6 RMS: 10/10
  - 96 neurons at <= 4 RMS with per-axis clipping: 9/10

## Final test: libero_object_swap task 5 ("pick up the tomato sauce and place it in the basket")
Program: `library/programs/candidates/atlas_reach.py`. It keeps general_reach's camera perception and phase logic but replaces
its dense R03 knob actuator with the atlas entries write.inrange.{x10,y10,z10}.swapfloor.k16 (48 named neurons, push <= 6 RMS,
a 3x3 solve for cross-talk). Belief comes from the listed atlas entries heads.proprio_anchor and vote.place (agentview vote muted
while reaching). Every executed action is the VLA's own; internal-only.

| run | episodes | result |
|---|---|---|
| Frozen | dev 0-5 | 0/6 |
| atlas_reach | dev 6-15 | 10/10 |
| Same program, actuator off | dev 6-15 | 0/10 |
| Same program, wrong sign | dev 6-10 | 0/5 |
| Same program, shuffled units | dev 6-10 | 0/5 |
| atlas_reach, held-out | 20-49 | 29/30 vs frozen 0/30, PROMOTED |
| atlas_reach_k32p4b (every set <= 4 RMS), dev | dev 6-15 | 9/10 |
| atlas_reach_k32p4b, held-out | 20-49 | 24/30 vs 0/30, PROMOTED |
| atlas_reach unchanged on object_swap task 0 | dev 0-4 | 5/5 |
| atlas_reach unchanged on object_swap task 3 | dev 0-4 | 5/5 |

I did not run the frozen VLA on tasks 0 and 3 in this run; the brief gives 0.0 for the swap suites.

## What failed
- Attention heads as in-range gain knobs (0x-3x). They are weaker than the MLP neurons and not specific: random head sets reach 0.1-1.2, and the sign holds on only 0.6-0.9 of observations.
- Hypothesis that grip neurons act only near the gripper decision. Refuted: the neuron writers act equally on decision and saturated chunks. No small neuron set switches the gripper in range; only the head set is phase-gated, and it falls below the 5x random bar.
- Strictly <= 4 RMS with 16 neurons per axis: 6/10. With 32 neurons per axis and joint clipping: 7/10. The cause was the program, not the units: a saturated z command scaled x and y down with it. Per-axis clipping fixed it (9/10 dev, 24/30 held-out).
- Only 12 neurons in total (the 4-neuron spatial-scene sets): 3/10. The units transfer, but 0.6 cm per 10 steps at 4 RMS is too little authority for the carry.
- The L0 speed writer does not transfer between scenes (1.01 to 0.24). Early-layer writers depend on the scene; late-layer writers do not.
- One edit after submission: atlas_reach.py gained a guard used only when PUSH <= 0 (the actuator-off ablation). It does not change behaviour at PUSH=6, before or after verification request 1.

## Best next open problem
The gripper. Translation and rotation now have sparse in-range writers, but the gripper still has none: it is a two-mode,
saturated output. The lead is the phase-gated head set (L10.5, L0.13, L11.6 up; L13.10 off) paired with the holding / decision
readers (L3.741, L5.861). Compile reader x head-gain into an appended gated unit (R10 style), so WHEN is read and WHAT is written
in range, then test whether it can close and open the hand on command in closed loop. Second: open problem 4. Find which L13/L15
cross-attention heads carry the named object's place, so the camera finder used by the final test can be replaced by the network's
own reading.

Files: `library/atlas/tools/` (sig_all.py, inrange_search.py, build_actuator.py, actuator_from_sets.py, natural_n10.py,
grip_decision.py, readers.py, crossdomain.py, write_entries.py), `library/atlas/measured/` (sig_all*.npz, inrange_*.json,
actuator*.json, grip_decision_B4.json, readers.json, crossdomain.json, natural_n10.json, closed_loop.json),
`library/programs/candidates/atlas_reach*.py`, `library/notes/JOURNAL.md`.
