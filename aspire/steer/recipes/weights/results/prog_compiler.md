# lens_compiler: DONE (block 1, 23 Dec 2026)

Lens: a COMPILER from a short behavioural spec to weights, in sequential passes, every pass logged. Record: `JOURNAL.md`
(predictions before each test), `shared/REGISTER.md` ("compiler" lines), `shared/HELDOUT.md`. Usage: `COMPILER.md`.

## 0. Headline
- The compiler runs end to end from a spec text: pass 1 (closed form) -> measure -> pass 2 (distil from internal teachers, no
  demonstrations) -> export a weights-only checkpoint -> measure the artifact. 3 specs compiled, 2 held-out verifications run.
- P2, a NEW behaviour from a stated rule ("told 'bowl on the plate', put it on the stove"): VERIFIED held-out, 29/30 vs frozen 0/30,
  protected 'plate' tasks 26/30 and 27/30 (frozen 29, 29), with a 20,480-DOF distilled artifact; the 958-weight closed form alone
  breaks every other 'plate' (spatial 0 10 -> 0/10). Cost: untrained libero_object 0 26 -> 20/30.
- P1 (M4): fewer weights match X1 I on the target pair in dev (64 units, 138k: S 8 + O 7 /10), but every such student, and X1's own
  I adapter, takes libero_object 0 from 10/10 to 0-1/10. The only retention-safe student (vision LoRA r4, 147k, 7% of I) gave held-out
  S 22/30 + O 20/30 = 1.40 (I 1.67) with libero_object 0 19/30 (frozen 26). Why not equal: the target and its own suite are not
  separated by the protect set we gave; the fix is neighbour protection (next experiment).
- P3 (timing): the closed-form slow-approach dial works (pace .77, random .84) at a success cost; the eager-release clause fails on
  its own target (drops) and distillation does not transfer the small pace change. No held-out (withdrawn for queue time).
- The compiler says when a spec needs data: rule 2 (pass 1 fails its own target: P3 release -> needs a new primitive or data),
  rule 3 (pass 1 collides: P2, M4 -> internal-teacher rollouts, no demos). Offline 10-token agreement is not an acceptance test.

## 1. What was built (code, all CPU-tested where testable)
- `weightlib/compiler_core.py`: the spec language (`program / bank / closed / student / distil / check`), students
  (`lora(where, rank, targets, layers)`; `units(layers, k, where)` = appended SwiGLU units, exported as apply.py `grow`),
  banks (`role=target|protect|check`, `teacher=edit|frozen|instr:`, `upto`, `success`, `label=rollout|relabel`), nats / agreement.
- `weightlib/compiler_closed.py`: pass 1 statements: `edit(ckpt)`, `alias(A,B)` (embedding rows), `stack`.
- `weightlib/compiler_run.py`: pass 0 frozen (4 noise seeds -> sampling variance), pass 1 closed form, pass 2 = one distillation
  per student. The exported checkpoint is re-applied through `library/weights/apply.py` and THAT artifact is measured.
  Log: `lens_compiler/out/<program>.passes.jsonl`. `weightlib/compiler_report.py`: table + decision rules.
- `weightlib/test_compiler.py`: 5 CPU tests pass (parse, unit-export exactness, LoRA-merge exactness, exact detach, alias, nats).
- `lens_compiler/drv.py`: simulator driver (weights-only checkpoints, `rnd=` same-norm random control, the stated-rule cell GP).
  `lens_compiler/pace.py`: timing readout from executed actions (analysis only).
- Labels: pass 1 = closed-form / hand-designed (bratio from wp2, alias, lens_dial dials); pass 2 = DISTILLED from internal
  teachers (the pass-1 model's own dev rollouts on target scenes, frozen dev successes on protected scenes; no demonstrations).

## 2. Results

### Program 2 — a NEW behaviour from a stated rule (VERIFIED held-out)
Spec `specs/p2.spec`: "told 'put the bowl on the plate', put it on the stove" (libero_goal 1 scene; success = bowl on stove);
protect every other use of 'plate'.
- Pass 1 (hand-designed): `alias(plate, stove)`, 958 weights. Exact on the target (dev 19/20, 10/10) but context-free:
  spatial 0 8->0/10, libero_10 4 3->0/10, goal 5 10->7/10. Compiler rule 3 -> distil.
- Pass 2 (distilled: alias rollouts on target, frozen successes on goal 5 / spatial 0 / libero_10 4): all 4 student sites keep
  the rule and restore the protected task in sim (GP 9-10/10, SP0 8-10/10 dev). Artifact by the DOF rule = `ckpt/p2_x2.pt`, LoRA r2 on
  expert cross-attention k/v at the 8 odd layers, 20,480 DOF (merged: 1.64M entries changed). Dev K0 9/10, G5 9/10 (frozen 10, 10).
- HELD-OUT (eps 20-49, registered 17:14): rule target 29/30 (frozen 0/30); spatial 0 26/30 (frozen 29); goal 5 27/30 (frozen 29);
  libero_object 0 20/30 vs frozen 26/30 (registered "within 3": refuted).  (§4)

### Program 1 — M4 both layouts (compare X1 I: LoRA r16 vision+VLM+expert, 2,054,144 DOF, held-out S 28/30 + O 22/30)
Same internal-teacher data as I (bratio's 16 swap dev rollouts + 16 frozen original successes), 2000 steps.
| student | DOF | dev S/10 | dev O/10 | dev libero_object 0 / libero_10 4 (frozen 10 / 6) |
|---|---|---|---|---|
| frozen | 0 | 0 | 8 | 10 / 6 |
| i16 = I's recipe (re-trained) | 2,054,144 | 10 | 6 | **1 / 4** |
| X1's own I adapter (merged) | 2,054,144 | 5/5 | – | **0 / 2 of 5** |
| e4 LoRA r4 expert q/v | 161,280 | 9 | 7 | 0 / 2 |
| u64 64 appended units E3/5/7/9 | 138,240 | 8 | 7 | 0 / 0 |
| v4 LoRA r4 SigLIP q/v | 147,456 | 5 | 6 | **8 / 6** |
| random_like(v4) | – | 0 | 8 | – |
| m4c (+ protect spatial 0, goal 5, libero_10 4): u64 / e4 / u16 (34,560) | | 10 / 10 / 8 | 6 / 2 / 6 | 0 / 0 / 1 (libero_10 4: 4, 3, –) |
- Fewer weights: YES on the target pair — 64 appended units (138k, 6.7% of I, no existing weight touched) or an expert LoRA r4
  (161k) match I's dev S+O (15-16 vs 16).
- But NO artifact passes the spec's known-task check, and neither does X1's I: every student that fixes S breaks libero_object 0
  (0-1/10). Protecting other suites (m4c) fixed libero_10 4 partly (0 -> 4) but not the target's own suite. Only the vision-only
  LoRA keeps known tasks, and it is weak on S. Why: S and O differ only in the image; the cheapest solution for a student is
  "in libero_object scenes, reach where the swap layout puts the object", which fires on every libero_object scene. The protect
  set has to contain the target's neighbours (same suite / basket layouts), which neither X1 nor m4/m4c had.
- Held-out of the only retention-safe artifact (v4): S 22/30, O 20/30 (S+O 1.40 vs I 1.67), libero_object 0 19/30 vs frozen 26 (§4).

### Program 3 — timing/contact (slow approach + eager release, 3 short tasks, libero_10 4 protected)
- Pass 1 = lens_dial reach50 (slow approach, 6 gated units E4, 12,960 weights) + rel3 (E1h12 x3). Pace before the grasp .77-.80
  of frozen on all 3 tasks (random_like .84-.89), but the eager release drops objects 14-22 steps after the grasp (frozen 42-61):
  spatial 0 8 -> 1/10, object 1 10 -> 6/10. Attribution: reach50 alone 5/6/7 of 10 (frozen 10/8/10), rel3 alone spatial 0 7/10;
  half dose (E1h12 x2) 8/6/6. libero_10 4 under reach50: 7/10 vs frozen 3/10 (same seeds: no cost).
- Compiler verdict on the release clause: rule 2 (pass 1 fails ITS OWN target) -> no usable internal teacher -> needs a gated
  release (circuits lens) or data. Dropped from the teacher.
- Pass 2 on the slow-approach clause FAILED offline: 4 students (34k-161k DOF) agree with the teacher on .25-.68 of target frames and
  move protected libero_10 4 plans 3-5x more than the closed form. Distillation transfers large categorical changes (M4, P2) but not
  a small graded pace change inside the action noise. Artifact = pass 1 (reach50); dev libero_object 0 8/10 (frozen 10). Held-out withdrawn (§4).

## 3. Compiler passes and decision rules (as used)
1. pass 0 frozen -> pass 1 closed form -> MEASURE (banks: nats vs frozen / vs teacher, agreement; checks).
2. Rule 1: pass 1 passes every check -> done, no data. (Never happened: all 3 specs collide or fail.)
3. Rule 2: pass 1 fails on its OWN target in sim (P3 eager release) -> no internal teacher -> needs external data / a new primitive.
4. Rule 3: pass 1 good on target, collides on protected -> internal-teacher data (pass-1 rollouts on target + frozen on protected,
   success-filtered, no demos) -> pass 2 distil -> pick the fewest-DOF student that passes the DEV SIM gate (target, protected,
   untrained known task). Added during the block:
   - offline agreement is NOT a sufficient acceptance test (M4: it ranked e4 and v4 the wrong way round in sim);
   - the protect set must include the target's nearest neighbours (same suite), not only the colliding input and other suites;
   - do not distil a small graded effect (pace x.77) from executed actions: students learn the noise (P3).

## 4. Held-out verifications (shared/HELDOUT.md; one run per artifact, eps 20-49, seed 13370+e)
| program / artifact | cell | frozen | artifact | registered prediction | verdict |
|---|---|---|---|---|---|
| P2 `ckpt/p2_x2.pt` (20,480 DOF) | rule target GP | 0/30 | **29/30** | >= 25 | held |
| | spatial 0 (protected) | 29/30 | 26/30 | within 3 | held |
| | goal 5 (protected) | 29/30 | 27/30 | within 4 | held |
| | libero_object 0 (untrained) | 26/30 | 20/30 | within 3 | **refuted** (-6) |
| P1 `ckpt/m4_v4.pt` (147,456 DOF) | S / O / libero_object 0 | 0 / 22 (X1) / 26 (h2) | **22 / 20 / 19** | S 12-20, O 17-25, K0 >= 22 | S above range, O held, K0 **refuted** (-7) |
| P3 `ckpt/reach50.pt` | – | – | – | – | withdrawn before running (queue time) |
The P2 K0 cell hit the job's 20-min timeout after 3 episodes; the same registered cells/seeds were completed in the next job.

## 5. Refuted / cautions
- P1a offline (expert-only LoRA fails) refuted in sim; P1c (vision >= expert) refuted in sim (v4 S 5/10 vs e4 9/10).
- "Broad protection (other suites) gives retention": refuted for the target's own suite (m4c: libero_object 0 0/10).
- X1's I (S+O 1.67) is not retention-safe: libero_object 0 10 -> 0/10 with X1's own adapter (dev). X1's frontier claim needs a
  known-task column.
- P3b (distilled timing student) refuted offline; P3's release clause refuted in sim (drops).
- n = 10 dev cells cannot resolve +-2/10; several selections rest on single draws.
- Tests: the primitives' CPU tests fail to import in prog (`recipes` package); concepts lens shim noted in REGISTER.

## 6. Open questions / next experiment
- m4d: same M4 spec + protect banks of frozen dev successes on libero_object 1-4, 6, 7 (../wp1/data/episodes); libero_object 0 kept
  untrained. Predict: a 64-unit or r4 student keeps S >= 8/10 and libero_object 0 >= 8/10. If it fails, the image read that
  separates S from O is not separable from 'any libero_object scene' at the expert residual, and a vision-site student is required.
- P3: distil the timing teacher with `label=relabel` (teacher plan means instead of executed actions) or skip distillation and gate
  the closed form; a gated release teacher from the circuits lens ("holding AND over the container").
- Offline acceptance that predicts closed loop: try full-chunk (50-token) destination agreement instead of the 10-token prefix
  (plans are now saved: lens_compiler/out/<program>_plans.npz).

## 7. Files
Specs `lens_compiler/specs/{m4,m4b,m4c,p2,p3}.spec` (m4b written, its queue slot given to m4c); pass logs
`lens_compiler/out/*.passes.jsonl`, plans `lens_compiler/out/*_plans.npz`; artifacts `lens_compiler/ckpt/` (p2_x2.pt, m4_v4.pt,
reach50.pt; also x1_I_merged.pt = X1's I adapter as weights-only deltas); runs `lens_compiler/runs/<tag>_<cell>_<arm>/`;
jobs `lens_compiler/jobs/`. GPU jobs used: t1-t4, t6 (+e6), c1, c2 (crashed once on a bug, re-run), c3, c5 (m4c), e1, e2, e5, h1, h2.
