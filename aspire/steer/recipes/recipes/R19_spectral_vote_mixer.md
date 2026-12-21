# R19 · Spectral vote mixer (picture and sentence disagree about WHERE)

**Symptom.** A trained scene with an instruction trained in ANOTHER scene. The hand closes between two places: the one trained for this picture
and the one trained for this sentence. Here: bowl "next to the ramekin" in the scene whose trained bowl is "next to the plate"; frozen grasps at
(-0.04, 0.30), half way between (-0.18, 0.36) and (0.00, 0.26).

**Discovery.**
- The place is a SUM of two memories. Planned grasp over 10 scenes x 10 instructions: scene .33, instruction .64, interaction .02 of the variance (cells shuffled:
  .82 interaction). An additive fit on half of the cells predicts the other half, another episode, to 3.4 cm (shuffled 15.6, instruction only 8.6).
- The two votes enter by different tokens of the expert's cross-attention (odd layers): agentview patches (81-100% scene factor) and
  instruction words + state token (56-98% instruction factor). The words carry nothing about the scene: no binding of "which bowl" to the picture.
- Along the 50 action tokens the vote sits in DCT modes 0-2. Patching those from the matched cell at expert L13 recovers .99 of the shift, modes 3-49 .03.
- Votes matter only early: correction recovers .79 / .51 / .26 / .10 at replans 0 / 1 / 2 / 3. Then the hand's own state decides.

**How to read it (about 5 GPU minutes, no simulator beyond start frames).** `tools/a4_grid.py` + `a5_anova.py` (grid and ANOVA), `a8_seg.py` (votes per token segment).

**How to steer.** `steerlib/votemix.py`, `programs/candidates/votemix_v2.py`, replan every 10 steps, no training:
1. `tools/votemix_build_mu.py`: mean mu of each segment's cross-attention output (replan, layer, flow step, modes 0-2) over the grid.
2. Replans 0-3, all odd layers: multiply the deviation from mu by 0 for the agentview, 2 for instruction words and state token. Leave the wrist alone.
3. Off from replan 4: with the hand on the right path the frozen VLA finishes. The mixer there closes too early and too high.
Gain: at least 1 / (instruction share); choose it on the grid of trained cells (1.6-2.2 is flat), not in the simulator.

**Evidence** (libero_spatial_task 8, frozen 0/10 dev at the same replanning).
Held-out (ep 20-49, driver): votemix 14/30, frozen 0/30. votemix_v2 24/30, frozen 0/30. Use v2: replan 3 is where the frozen VLA swings back
toward the other bowl.

| dev episodes | program | success |
|---|---|---|
| 0-19 | votemix (replans 0-2) | 13/20 |
| 0-19 | votemix_v2 (replans 0-3; closes at the named bowl 20/20) | 14/20 |
| 0-9 | CONTROL opposite mix (picture x2, sentence x0): goes to the scene's trained bowl | 0/10 at each schedule |
| 0-9 | CONTROL same edit rotated to a random direction, equal norm | 0/10 at each schedule |
| 0-4 | picture muted only | 0/5 |
| 0-4 | sentence amplified only | 2/5 |

Offline, 90 mismatched cells, held episode: miss 12.0 -> 6.0 cm (target 9.8 -> 1.3); opposite mix 22.2; random 12.3; modes 3-49 11.9. Guidance against an
empty instruction (known lever): 8.4 at best, target 8.4. Full band equals modes 0-2: the restriction explains, it does not add success.

**Limits.** The amplified vote is a remembered PLACE, not a reading of the scene: with the mixer on, erasing the named bowl from the image moves the plan by only 0.8 cm.
So it works only if the object stands where that sentence was trained. It needs start frames of the trained scenes to build mu.
**Might also fit.** libero_object: scene .83, instruction .17, interaction .00; offline on 90 mismatched cells the mixer cuts the miss from 7.5 to 3.4 cm (3.0 with
image and wrist 0, instruction 3). Not run in the simulator.
**Remaining failures.** Slips, and the bowl laid on the plate's rim against the other bowl, which stands there only in this scene.
**Always on is harmful:** it moves the plan of matched (trained) cells by ~5 cm; a detector of the conflict from linear probes failed.
**Cost.** ~30 min of analysis to the program, 110 program episodes on development + 74 frozen recordings, no training.
**Failed on the way.** Muting single image patches (< 1.2 cm each), 2-D Fourier bands of the patch grid (no band carries the vote), dynamic modes of the flow (it is a
straight line), Jacobian directions (hold 1.4% of the instruction code, null level of the scene code), a single switch head (best of 120: .06), rescaling by vote norm.
**Side finding.** The same low-mode patch at expert L1 moves the grasp the OPPOSITE way (-.92): early layers hold "where my plan is now", late ones "where it should go".

**Operator check (2026-12-21), starts 20-49, new seeds.** votemix_v2 27/30; opposite mix 0/30; random direction at equal norm 0/30.
**No transfer.** Program unchanged on the suite's nine other tasks, starts 20-29: 5/90, frozen 7/90; on "on the cookie box" 3/10 against frozen 6/10. This is a fix for one
diagnosed situation, not a general program: run the diagnosis first, and switch it on only where the sentence's remembered place is the right one.
What does carry over is the diagnosis (grid of scenes x instructions, then ANOVA): it shows whether a miss is two memories being averaged.
**Running the diagnosis tools.** Run from the work folder, in this order: `a4_grid.py` (writes `outputs/grid_*`), `a5_anova.py`, `a8_seg.py`, `votemix_build_mu.py` (writes `outputs/mu_phase.npy`,
which the program loads as `directions/votemix_mu_spatial.npy`). They need recorded start frames in `outputs/rec/`. Shared code: `tools/votemix_core.py`. Not rerun from the library.
