# keep: does protecting the target's own suite keep an untrained neighbour? And do the word swaps hold on held-out episodes?

24 Dec 2026. Development = start states 0-9, seed 33370+e. Held-out = start states 20-49, seed 13370+e, registered in shared/HELDOUT.md before
running, one run each. Paired tests are exact two-sided McNemar against frozen on the same seeds; intervals are 95% (adjusted Wald) on the
paired difference. S = libero_object_swap 5 (moved tomato sauce), O = libero_object 5, OBi = libero_object i.

## Verdict
- **The recorded prediction is refuted**: no u64 or r4 student reaches S >= 8/10 and OB0 >= 8/10. Neither do i16 or the two follow-ups.
- **"The repair always destroys its neighbours" is refuted too.** With same-suite protection the untrained OB0 scores 18/30 held-out, where
  X1's own arm scores 1/30 (frozen 26). The repair stays (S 23/30, frozen 0; O 24/30, frozen 22).
- **It is still not "kept"**: OB0 loses 8/30 [-.43, -.07]. Over the three untrained neighbours: 61/90 vs 78/90 (lost 19, gained 2, p = .0002).
- **The suite of the protect data is what matters, not its amount** (control at equal episodes and steps, one student: 17/30 vs 0/30).
- **Word swaps hold on held-out episodes**: 28, 21, 27 of 30 (wrong word 0, random 0, teacher 28, 25, 29).

## Part A, development (every student; x/10)
Protect set of m4d: 90 frozen successes on libero_object 1, 2, 3, 4, 6, 7. OB0, OB8, OB9 are never in any bank. All students: DISTILLED.

| student | DOF | protect data | S | O | **OB0** | OB8 | OB9 | libero_10 4 | OB1* | OB7* |
|---|---|---|---|---|---|---|---|---|---|---|
| frozen | 0 | | 0 | 8 | **10** | 9 | 9 | 6 | 10 | 10 |
| m4 u64 (old) | 138,240 | O only | 8 | 7 | **0** | 0 | 0 | 0 | | |
| m4 e4 (old) | 161,280 | O only | 9 | 7 | **0** | 0 | 0 | 2 | | |
| m4 v4 (old) | 147,456 | O only | 5 | 6 | **8** | 8 | 9 | 6 | | |
| m4 i16 (old, X1 I's recipe) | 2,054,144 | O only | 10 | 6 | **1** | 0 | 2 | 4 | | |
| m4d u64 | 138,240 | O + same suite | 2 | 6 | **8** | 8 | 9 | 5 | 10 | 10 |
| m4d e4 | 161,280 | O + same suite | 8 | 4 | **6** | 4 | 7 | 5 | 10 | 8 |
| m4d v4 | 147,456 | O + same suite | 9 | 7 | **5** | 8 | 8 | 3 | 10 | 8 |
| m4d i16 | 2,054,144 | O + same suite | 8 | 7 | **7** | 9 | 8 | 3 | 10 | 8 |
| **control** m4x e4 | 161,280 | O + 90 episodes of spatial / goal | 10 | 7 | **0** | 0 | 0 | 2 | 1 | 0 |
| F1 m4f i16 | 2,054,144 | O + 205 same-suite episodes | 9 | 8 | **6** | 9 | 9 | 5 | 10 | 8 |
| F2 m4f v16 (vision r16) | 589,824 | O + 205 same-suite episodes | 6 | 6 | **8** | 9 | 9 | 3 | 10 | 9 |

\* protected in m4d / m4f, untrained in the control. Old rows: OB8 and OB9 measured here, the rest from ../prog.
Repair and retention trade off across students. More protect episodes (F1) brought OB8 and OB9 to the frozen score but not OB0.

## Part A, held-out (30 episodes per cell)
Artifact: `lens_compiler/ckpt/m4d_i16.pt` (sha256 36eadb988d1e), chosen by the rule written before any run (among S >= 8, highest min(S, OB0)).

| cell | frozen | m4d i16 | lost / gained | p | paired difference | X1's I |
|---|---|---|---|---|---|---|
| S | 0 | **23** | 0 / 23 | 2e-7 | +.77 [+.55, +.89] | 28 |
| O | 22 | **24** | 1 / 3 | .63 | +.07 [-.07, +.20] | 22 |
| OB0 (untrained) | 26 | **18** | 9 / 1 | .021 | -.27 [-.43, -.07] | **1** (lost 25, gained 0, p = 6e-8) |
| OB8 (untrained) | 25 | **20** | 5 / 0 | .063 | -.17 [-.30, -.02] | not run |
| OB9 (untrained) | 27 | **23** | 5 / 1 | .22 | -.13 [-.28, +.03] | not run |
| libero_10 4 (untrained, other suite) | 20 | **14** | 10 / 4 | .18 | -.20 [-.42, +.04] | not run |

m4d i16 vs X1's I on the same seeds: OB0 18 vs 1 (gained 17, lost 0, p = 2e-5); S 23 vs 28 (p = .13). S + O = 1.57 (X1's I 1.67, v4 1.40).
The X1 caveat is now a held-out number: 1/30 on libero_object 0.

## Why the neighbour is lost, and what protection does (analysis only, after selection; no simulator state used)
1. **Separability** (`jobs/probe.py`: linear probe "S scene" vs others, reach frames, tested on scenes it never saw). This is not the obstacle.

| negatives given to the probe | OB0 called "S", expert E3-E9 | OB0 called "S", connector tokens | AUC S vs OB0, expert / connector |
|---|---|---|---|
| O only (m4) | 100% | 100% | .00-.01 / .78-.86 |
| O + other suites (control) | 100% | 100% | .23-.54 / .96-.98 |
| O + same suite (m4d) | 0-37% | 0-5% | .97-1.00 / 1.00 |

   Ranges cover two sets of OB0 rollouts. The information is there at both sites, but the boundary only falls in the right place when the
   negatives come from the suite. This matches the closed loop, control included. The expert-site probe is not clean: with same-suite negatives it
   also calls 37-53% of held-out O frames "S" (connector tokens 2%, but they catch only 55% of frozen-visited S frames).
2. **What the student does wrong** (`jobs/traj.py`, dev OB0, hand position at the first close). In OB0 the soup stands where the swap layout puts
   the tomato: frozen OB0 closes at (-.099, -.244) m, the S teacher at (-.093, -.241). So the earlier explanation ("it reaches where the swap
   layout puts the object") cannot be right: that reach would succeed. The control student closes 6-11 cm beyond the soup (mean shift
   -.069, -.051), in the direction of the O -> S displacement. It behaves as if it had learned "move the reach over", applied on top of a reach that was
   already right. Protection cuts the mean shift to (-.018, -.010); the three failures are the three largest y overshoots. n = 10, post hoc.
   Reading: a correct gate with a leak of 1-4 cm, against a grasp tolerance of about that size.

## Part B: word swaps, held-out (30 episodes per cell). Edits: CLOSED-FORM
Rule fixed before new offline scores: vlm2s at alpha 1, then 1.25, 1.5 until rec_task >= .7 with known drift < .02, else xkv8s at alpha 1.

| swap | rule's choice (rec_task, drift) | wrong word | **edit** | random | teacher | edit vs teacher | OB0 (frozen 26) | libero_10 4 (frozen 20) |
|---|---|---|---|---|---|---|---|---|
| stove -> plate | vlm2s a1.25 (.75, .009) | 0 | **28** | 0 | 28 | .00 [-.14, +.14] | 26 (lost 2, gained 2) | 15 (-.17 [-.36, +.05]) |
| bowl -> wine bottle | xkv8s a1 (.60, .038) | 0 | **21** | 0 | 25 | -.13 [-.32, +.07] | 29 (lost 0, gained 3) | 14 (-.20 [-.40, +.02]) |
| cabinet -> stove | vlm2s a1 (.91, .007) | 0 | **27** | 0 | 29 | -.07 [-.17, +.04] | 28 (lost 1, gained 3) | 16 (-.13 [-.32, +.07]) |

Edit vs wrong word: p <= 1e-6 for all three. libero_object 0 shows no drop. libero_10 4 is lower for all three edits (45/90 vs 20/30); no single drop
is significant, and all three share one frozen run, so a cost of about 5/30 is likely but not established.
Rule vs best development result: they disagree for stove -> plate (dev best a1.5, 9/10) and cabinet -> stove (dev best vlm2 or xkv8s, 10/10).
The rule was used; neither chosen dose had been simulated before. They agree for bowl -> wine bottle (dev xkv8s 10/10).

## Predictions
| prediction | outcome |
|---|---|
| On record: a u64 or r4 student with S >= 8 and OB0 >= 8 | **refuted** (u64 2/8, e4 8/6, v4 9/5) |
| Mine: one of the four m4d students reaches both (65%); i16 does (60%) | refuted (8/7) |
| Mine: OB8 and OB9 within 3/10 of OB0 for each student | held |
| Mine: control OB0 <= 3/10 | held (0) |
| Mine: O <= 7/10 for the expert students | held (6, 4, 7) for m4d |
| Mine: u64 worst on OB0 among students with S >= 8 | not testable (u64 S = 2) |
| F1, F2 reach both (45%, 35%) | refuted (9/6, 6/8) |
| Held-out A as registered | held except O 24 (range 17-23) and OB8 drop 5 (<= 4) |
| Held-out B as registered; mine: OB0 within 4/30 | all held |

## What it means for the limits claim
- Do not state "a trained repair of the moved object necessarily breaks its suite", nor "the scenes are not separable at the student's site".
- What the data support: *distillation generalises the repair to the whole suite unless the protect set samples that suite. Sampling six neighbours
  recovers most of an unseen one, but a residual cost remains (about -.19 success over three unseen neighbours), and no student we trained removed it.*
- This is an empirical residual for one target, one policy and up to 205 protect episodes, not a proven limit. F1's OB8 and OB9 at the frozen score
  on development suggest the residual can shrink for some neighbours; that was not verified held-out.
- For the compiler: same-suite protect banks are mandatory, and a repair needs an untrained same-suite check. X1's 1.67 should be quoted with OB0 1/30.

## Deviations and caveats
1. Protect episodes are fresh frozen rollouts (start states 0-15), not ../wp1 episodes, which cover only start states 0-3 (23/24 successes there).
2. Steps: 7,400 instead of 2,000, frames drawn uniformly, so each frame is seen as often as in m4 (4.2 times) and S gets the same number of steps
   but a smaller share. F1/F2: 10,000 steps, about 3 views. So m4 vs m4d also differs in training length; only the e4 control isolates the suite.
   The control's episodes are shorter (1,049 vs 1,272 frames), with the same steps.
3. The control was run for e4 only, not for i16, the held-out artifact (time). e4 has S 8/10 but O 4/10.
4. OB0 development scores enter the selection rule, as the brief allows (go / no-go). The held-out numbers are the unbiased ones.
5. Development cells are n = 10; differences of 2-3/10 between students are within noise. One training seed per student.
6. The atlas rule gives its threshold as a range (.6-.8); I fixed .7 before the new scores. With .6, stove -> plate would have used a1 (2/10 dev);
   with .8, xkv8s.
7. A first call of `jobs/mkA.py` used an unfinished bank; its specs were overwritten before any training.
8. The probe and hand-position analyses were made after selection and used extra development rollouts of OB0, OB8, OB9.

Files: specs `lens_compiler/specs/{m4d,m4x,m4f}.spec`; checkpoints `lens_compiler/ckpt/`; runs `lens_compiler/runs/{d,h,b,b2,pr}_*`,
`lens_concepts/sim/hB_*`; jobs and analysis `jobs/`; `JOURNAL.md`.
