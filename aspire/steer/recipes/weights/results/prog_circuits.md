# lens_circuits: DONE (written ~50 min before the end; all jobs finished)

All simulator numbers: development episodes 0-9 (frozen swap-5 0-19), seed 13370+e. Frozen and same-norm random-gate controls on
the same seeds. Every draw is in lens_circuits/runs/*/episode_*.json; `python lens_circuits/an_a3.py` prints the table with draw strings.
- Driver check: frozen original-5 draws 1110101110 are identical to X1's driver on the same seeds.
- No held-out episode was used. One registration (vis_K8) was made, then withdrawn before running when dev showed a leak.
- Object positions from the simulator were used ONLY as analysis labels in (b). No edit contains simulator internals.
- Journal with predictions written before each test: lens_circuits/JOURNAL.md.

## (b) The missing visual variable
**Answer: not linearly readable anywhere tested.** Offline, frozen policy.

Design:
- 200 libero_object / _swap scenes (init 0-9). In each, the 6 objects present are named in turn ("pick up the X ...").
- Plus 1,086 reach frames of object 5 / swap 5.
- Labels: the named object's world xy and agentview pixel. The projection was verified by overlay.

Results:
- **The plan ignores the word.** Within a frame, the planned grasp point moves by 0.00 (x) / 0.02 (y) of the named object's displacement.
  The objects themselves are 10-13 cm apart (sd). On reach frames the plan moves 0.8-1.2 cm.
- **Expert residual and heads:**
  - E0-E15 MLP inputs: within-frame R2 ≤ 0.02.
  - Head agentview-attention centroids: |r| ≤ 0.27.
  - Pre-O head outputs: R2 ≤ 0.12.
- **VLM name tokens (V0-V15) and expert cross-attn k/v at the name:** R2 ≤ -0.28 for location.
  - Name identity is read at 1.00.
  - The expert attends to the name (best head E7: 0.49 of its mass).
  - So the word arrives as an identity code with no grounding.
- **Image patches:** naming a different object changes the patch states by 0.2-0.7%. The change is not localized at the named object
  (0.32-0.38 vs 0.28-0.39 for a control object).
- **What is readable: the LAYOUT.** Swap-5 vs original-5 with identical words separates at every expert layer
  (leave-episode-out AUC 1.000, margin +0.25 to +0.72).
- Consequence: a visual circuit can gate on the scene/layout. It must take its goal from an internal teacher.

## (a)/(c) Circuits built
All are appended bias-free SwiGLU units in expert L4, active at the last flow step.

| circuit | gate fit | swap 5 / spatial (target) | protected (orig 5 / obj 0 / lib10 4) | random gate |
|---|---|---|---|---|
| spring v1: when(spatial & closed) z += 4(1.10-z) | token means | sp0 8→4, sp1 9→4 | -/10→3/3→0 | 0/10, 0/10 |
| spring v2 | per token, 1 noise draw | sp0 8→2, sp1 9→7 | -/4 of 4/- | 0/10 |
| spring3 | per token, 4 noise draws | sp0 8→2, sp1 9→1 (carry z +7 cm at lift, then hovers; never releases) | -/10=10/3→4 | 0/10 |
| vis_K8: when(layout=swap5 & before first close) xy += 8(goal-hand) | per token, 1 noise draw | swap 0/20→3/10; reach redirected 10/10 (2 cm overshoot) | 7→4/10→8/3→0 | 0/10 |
| vis_K16 | same | 2/10 | - | - |
| **vis3_K8** (bias-corrected goal) | per token, 4 noise draws | swap 1/10; reach redirected 10/10 to ~1 cm | **7=7 / 10=10 / 3→4** | 0/10 |

How the circuits are built:
- Gate rows and hand readers are FITTED: ridge regression on proprio and recorded-action labels, plus scene identity.
- The goal is an internal-teacher constant: wp2_bratio's hand xy at its first close.
- Write columns are closed form: pinv of the L4 step-9 Jacobian.

Comparison with X1 (dev, not held-out):
- vis3: S+O = 0.1 + 0.7 = 0.8.
- X1 held-out: closed form 1.0, distilled 1.67. **vis3 does not beat X1.**
- It does three things X1's closed forms did not do together: it redirects the reach on the target, keeps the protected layout,
  and uses no demonstration.
- Its limit is the grasp at the new spot.

## Primitives for the compiler
Code: weightlib. CPU tests in weightlib/test_circuits.py: 4 pass.
- **circuits_core:** reader (chunked ridge), const_row, indicator, and_gate, ramp_pair, p_control, edit/merge/save, unit_out, write_column.
- **circuits_prims.fit_gate(X, on, protect, step, wprot, pmargin, amax):** FITTED gate over (sample, flow step).
  - Holds the protect-set max at -pmargin and caps the scale.
  - Input: per-token samples from several flow-noise draws (see lens_circuits/build_v3.py, jobs/cap8.py).
- **gated_p(...):** when(cond): axis += K(setpoint - reader). A P-controller in 2 units per axis.
- **gated_write(...):** when(cond): axis += amount.
- Proven in closed loop:
  - Exact-off gates: spring3 on object 0 = frozen 10/10; vis3 on original 5 = frozen 7/10.
  - Reach control: 10/10 reaches to within ~1 cm.
- Not proven: a useful end-to-end behaviour from a circuit alone.

## Rules (refuted assumptions)
1. Fit and verify gates per token and per flow step, never on token means. v1 leaked: known-task |d cmd| up to 4.0.
2. Fit gates over several flow-noise draws and check exact-off on held-out draws.
   - A one-draw bank showed protect max g = -110 offline, yet the gate fired in closed loop (orig 5 7→4, lib10 4 3→0).
   - The 4-draw fit holds (7=7, 10=10).
   - The held-out-noise offline check flags the leak before the simulator does.
3. bf16 rounding of a gate row at scale a≈1100 moves g by ±11 (q99). Keep protect max ≤ -(6 + rounding) and cap a.
4. A P-controller's closed-loop bias (here 2 cm) can be calibrated from your own rollouts' proprio (legit). It removed the overshoot.
5. A constant setpoint while holding blocks placing (REFUTED: "the policy's own descent overrides a soft spring"). Setpoint circuits need a
   phase exit, i.e. a second stage ("near release: fade / descend, then release").
6. Never index an NpzFile inside a loop. My j3 reached 30 GB RSS and the guard killed it.

## Open questions / next experiment
- swap 5 under vis3: the hand is at the tomato sauce in 10/10 episodes, but the grasp fails 9/10. Find out why: inspect the wrist
  view at the close and the gripper timing. Two candidate fixes:
  - a second stage gated on "at goal & before close": descend + close (eager close is advanceable, per the dial lens);
  - or use vis3 as the INTERNAL TEACHER for the reach, plus bratio for the grasp, in a distillation pass.
  The pass is the compiler's: the circuit gives demonstrations of a correct reach with the protected layout intact.
- Held-out (20-49) for vis3 was not run: queue time. Register first if it is run.
- Is the word→location binding absent only in libero_object (two trained spots) or everywhere? Run the same within-frame
  renaming test on libero_goal / spatial scenes.
