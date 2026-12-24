# X1 results: weight edits vs gradient training (pre-registered test, limits_theory.md §4)

Run 23 Dec 2026, from 13:00, one simulator/GPU job at a time. Predictions P1-P7 are as written on 22 Dec; nothing in them was changed.
Every run is reported, including the extras added after the primary results; no best-of. Held-out episodes 20-49 were used only for evaluation.
Code: `drv.py` (driver; seed = base + episode for numpy/random/torch), `analyze.py` (tables, test), `jobs/*.sh`, `JOURNAL.md`.

> **Caveat added after the run (24 Dec, from `../keep/RESULTS.md`; first seen in `../prog/lens_compiler/DONE.md`).** X1 scored only S
> and O; it had no known-task check. Arm I's own adapter scores **1/30 on libero_object 0, held-out** (frozen 26/30; development 0/10
> vs 10/10). So the 1.67 is success on the two layouts trained on, NOT a repair that keeps the neighbouring tasks. The other LoRA arms
> were not checked on known tasks. The same recipe trained with 90 frozen episodes of six neighbouring libero_object tasks: held-out S 23,
> O 24 (sum 1.57), libero_object 0 18/30, never trained on. The verdicts on P1-P7 are unchanged: they use only S, O and the P7 tasks.

## Stage 1 cells (M4: libero_object_swap 5 = S, libero_object 5 original tomato-sauce layout = O; held-out 20-49, seed 13370+e)

| arm | what | S/30 | O/30 | S/30 + O/30 |
|---|---|---|---|---|
| frozen | – | 0 | 22 | 0.73 |
| E bratio | closed-form connector transport + 2 name rows (`ckpt/wp2_bratio.pt`) | **30** | 0 | 1.00 |
| E bugw | scene-guarded connector + 4 scene-gated units (`ckpt/wp2_bugw.pt`) | 16 | 14 | 1.00 |
| G n=1 | LoRA r16, 1 swap demo + 1 original demo | 5 | 16 | 0.70 |
| G n=4 | 4 + 4 | 9 | 19 | 0.93 |
| G n=16 | 16 + 16 | 17 | 23 | 1.33 |
| G swap only | 16 swap demos | 12 | 2 | 0.47 |
| I | LoRA distilled from internal teachers (bratio on 16 swap dev rollouts + frozen on 16 original dev successes), no demos | 28 | 22 | **1.67** |

LoRA arms: rank 16 on q/v of the SigLIP encoder, the VLM and the action expert (2,054,144 parameters, 0.46%), flow-matching loss on
the executed actions of each training episode, 2,000 steps, lr 1e-4, batch 1, no anchor (`library/tools/kd_train.py --teacher self`),
always on at test (`library/programs/x1_adapter.py`). Edits loaded with copies of `weights_program.py` (only CHECKPOINT changed):
`library/programs/x1_wp2_{a80,bratio,bugw}.py`.

## Stage 0 (M2: libero_10_lan task 4 start states, held-out 20-49, two noise draws, seeds 13370+e and 23370+e)

| | draw 1 | draw 2 | pooled |
|---|---|---|---|
| J_T: frozen, trained wording on the lan scenes and lan start states | 16/30 | 15/30 | 31/60 = 0.52 (Wilson 95%: 0.39-0.64) |
| a80 on the reworded task, same episodes and seeds | 12/30 | 11/30 | 23/60 = 0.38 (0.27-0.51) |

Paired by (episode, draw): a80 succeeds where T fails 8 times, the reverse 16 times. Exact one-sided sign test of a80 > T: **p = 0.97**.
(The opposite direction, a80 < T, gives p = 0.08: not significant either.)

How J_T was obtained: libero_10_lan 4 and libero_10 4 have the same BDDL apart from the `(:language ...)` line, but **different
init-state files** (max abs difference 0.03-0.055 per state; no lan state equals any libero_10 state). So running libero_10 task 4
would not have given the same start states. Instead the driver ran the libero_10_lan 4 task (its BDDL and its init states)
with the task's instruction replaced by the trained libero_10 4 wording "put the white mug on the left plate and put the yellow and
white mug on the right plate" (cell `aT` in `drv.py`; an input substitution made by the driver, not by a program).

## P7 (bratio on other libero_object tasks, held-out 20-29, seed 13370+e, 10 episodes each)

| task | shares an edited token? | frozen | bratio | drop |
|---|---|---|---|---|
| libero_object 3 "bbq sauce" | yes ("sauce") | 10/10 | 0/10 | 10 |
| libero_object 1 "cream cheese" | no | 10/10 | 8/10 | 2 |

The no-shared-token task was chosen by a rule before running: the first libero_object task with neither "tomato" nor "sauce" that is
not the alias target (task 0, alphabet soup).

## Predictions

| # | prediction | result | refutation criterion (literal) | verdict |
|---|---|---|---|---|
| P1 | J_T(M2) in 0.25-0.55, a80 within 0.15 of it | J_T 0.52, a80 0.38, difference -0.13 | a80 > J_T with paired one-sided p < .05: p = 0.97 | **held** (both numeric parts also inside their ranges) |
| P2 | on S, LoRA n=1 ≤ 20/30; n=16 ≥ 25/30 (a tie) | n=1 5/30, n=4 9/30, n=16 17/30; edit 30/30 | n ≤ 4 reaches 27/30 (no), or n=16 under 20/30 (**yes, 17**) | **refuted**: training at n=16 does not tie the edit on the target; the edit wins on S at every n tried |
| P3 | every closed-form variant S+O ≤ 1.25 | bratio 1.00, bugw 1.00 | a closed-form variant without a new reader reaches 1.5 (no) | **held** (2 variants tested) |
| P4 | G crosses between n=1 and n=16: ≤ 1.25 at n=1, ≥ 1.4 at n=16 | n=1 0.70, n=4 0.93, n=16 1.33 | sum under 1.25 at n=16 (no: 1.33), or 1.5 at n=1 (no) | **not refuted**, but the point prediction missed: 1.33 is above the frontier (1.25) and below the predicted 1.4 |
| P5 | I crosses too (≥ 1.4) | I 1.67 (S 28, O 22) | I ≤ 1.25 while G n=16 ≥ 1.4 (no on both counts) | **held**; I beats G n=16 (1.67 vs 1.33) |
| P6 | G on swap demos only loses the original (O ≤ 12/30) | O 2/30 (S 12/30) | O ≥ 20/30 (no) | **held** |
| P7 | bratio drops the shared-token task by ≥ 4/10, leaves the other within 1/10 | bbq 10 → 0; cream cheese 10 → 8 | no drop (there is a drop of 10) | **held** on the criterion; the second clause missed by one episode (drop 2, n = 10) |

## Reading

- **Ceiling (P1).** On the held-out M2 states the frozen policy with the trained wording scores 0.52 and a80 0.38. The edit does not
  exceed its teacher; if anything it sits below it (p = 0.08). The development hint that a80 beat its teacher (22/40 vs 3/10, other
  start states) does not replicate on matched states.
- **Target only (P2).** The demo-trained LoRA never reaches the edit on the moved object: 5, 9, 17 of 30 at n = 1, 4, 16, against 30/30.
  The predicted tie at n=16 failed.
- **Target + protected layout (P3-P6).** Closed-form variants sit on S+O ≈ 1.0 (bratio: all swap, no original; bugw: half and half).
  Gradient training on both layouts passes that frontier only at n=16 (1.33). Training without demos on the internal teachers' rollouts
  goes further (1.67: 28/30 swap, 22/30 original = frozen). The collision is in the inputs: trained on swap demos alone, the LoRA erases
  the original layout as the edit does (O 2/30).
- **Main takeaway.** Where the protected input collides with the target (low R), the closed form is stuck at its gate's frontier
  and gradient descent on both situations is what crosses it; and the best crossing used no demonstrations at all, only the
  edit and the frozen policy as teachers. The solver, not the demonstrations, did the work, which is the DISTIL cell of §3.
  (Read with the caveat at the top: this crossing breaks libero_object 0.)

## Confounds and deviations from the plan

1. **Swap demonstrations are not human.** No LIBERO human demos are available offline (the earlier limit study streamed them from
   Hugging Face). Swap demos come from session 9's `compare/s9/record/library/programs/objswap_pick12.py`, run with that arm's own
   code (agentview template location + wrist-camera servo, scripted grasp, then the frozen VLA carries to the basket; no simulator
   internals) on swap dev states 0-19: 20/20 successes, demos = episodes 0..n-1. They are hybrid (scripted grasp, VLA carry) and
   jerkier than the policy's own actions (mean step-to-step |Δa_xyz| 0.058 vs 0.033 for bratio rollouts). So G vs I confounds
   "demonstrations vs internal teacher" with "a foreign scripted action style vs the policy's own style". Part of the G deficit may
   be the scripted teacher, not demonstrations as such.
2. **Original-layout demos = frozen successes** on libero_object 5 dev states 0-19 (seed 13370+e): 17/20 succeeded; G_n used the
   first n successes (episodes 0,1,2,4,6,7,8,10-18 for n=16). I uses the same 16 frozen successes as its original-layout teacher,
   so I and G n=16 differ only in the swap half. Keeping successes only uses the simulator's success bit (as for every demo set).
3. I's swap teacher = bratio rollouts on swap dev states 0-15 (16/16 succeeded), executed actions as targets (the "self" mode of
   kd_train), not teacher chunks recomputed on student states.
4. LoRA sites: vision + VLM + expert q/v as the plan says (the s11 limit study used vision + VLM only).
5. P7 used 10 held-out episodes per cell (20-29), frozen and bratio.
6. Driver: my own `drv.py` (modelled on `wp1/p2/sim.py`), not `scripts/run_program.py`, so the trained-wording substitution and
   held-out episodes could be run; the same `run_episode` and weight-restore check as `run_program.py`.
7. Stage 0 a80 was also measured by the earlier operator driver at 10/30 held-out (different seeds); here 12/30 and 11/30.
8. Each primary cell is one noise draw of 30 episodes (±0.15-0.18 at 95%). The verdicts of P2 (17 vs threshold 20) and P4
   (1.33 vs 1.25/1.4) are close to their thresholds; see the extras for a second draw.

## Extras (added after the primary results; not used for verdicts)

(filled below)
