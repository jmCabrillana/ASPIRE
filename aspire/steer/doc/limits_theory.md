# Weight edits versus gradient training: bounds, a map, and a test

22 Dec 2026. Theory and plan only; no new runs. Evidence: `outputs/compare/s11/ops/{limit,limit_robot,fisher}`, `outputs/compare/modes`, `outputs/weightprog/wp1/{DONE2.md, p2/MECHANISM.md, data/LIMIT_*}`, `recipes/atlas/ATLAS.md`, `recipes/weights/WSP_*_PLAYBOOK.md` §6. The wp1 run was still writing when read (`LIMIT_LOG.jsonl`: 2,143 edits, 39 simulated).

Labels: **[proved]**, **[first order]** (proved for the linearized network), **[model]**, **[conjecture]**.

## 0. The answer in short

1. An edit and a fine-tune are the same kind of object: a change Δ to the same weights. An edit never wins through expressive power. It wins through selectivity, or because training on few demonstrations fails for reasons other than missing information.
2. An edit built without demonstrations copies an *internal teacher*: the frozen policy under another input, or after a short corrective movement. Its success is pinned to the teacher's success J_T (bound B1). More weights do not lift it.
3. The copy can be written in closed form when the variable the fix depends on can be read and written at one site (B2). Old behaviour survives when the failure's inputs are separable from the inputs to protect (B3).
4. Training overtakes an edit in two places only: above the teacher's ceiling, and where the fix or its gate needs a variable that no small reader provides.
5. One regime prediction was falsified and no size prediction has held. The map is mostly retrodiction; §4 makes it prospective.

## 1. The comparison

π_θ maps an observation o (two images, robot state, instruction) and flow noise to a chunk of 50 actions; 10 are executed, then it replans. θ has 450,046,176 weights. A failure situation x is a distribution of episodes. J(π; x) is closed-loop success; J_F is the frozen policy on x, J_0 the frozen policy on the trained situation.

Every method returns a Δ (possibly with appended units). Methods differ in what Δ may be computed from.

| source | symbol | size in our runs |
|---|---|---|
| frozen weights, forward and backward passes | θ | free |
| unlabelled observations of x and of trained tasks | U | 16–2,400 frames |
| designer statements: alignment, alias, constants, sites, dose | K | tens to a few hundred bits |
| success of simulated candidates | S | ≤ 1 bit per episode; about 380 episodes for M2 + M4 |
| demonstrations by an outside expert in x | D_n | n = 19–157 episodes, 10⁵–10⁶ raw bits |

- **Weight edit (E).** Δ = g(θ, U, K, S), with g closed-form or hand-designed: no optimizer loop, no D_n. Forms: direction removal from k columns, rank-one key-to-value writes, rotary-phase reprojection, token-row substitution, appended gated SwiGLU units.
- **Internal-teacher training (I).** Gradient descent toward the frozen policy's own actions under a teacher input. No D_n. This is the "data-free LoRA" of 16 Dec: E's information, G's solver.
- **Gradient training (G).** LoRA of rank r at chosen sites, or a full fine-tune, with the flow-matching loss on D_n.

Budget axes, reported for every Δ: (1) size: nonzero entries, rank, Frobenius norm; (2) output movement in nats per chunk on target and on known frames (Gaussian approximation with the policy's seed-to-seed variance; noise floor 310–490); (3) external information |K| + |S| + |D_n|; (4) compute, including search (2,143 candidate edits for two targets); (5) held-out success on x and on a protected set that includes tasks sharing inputs with x.

## 2. Derivation

### 2.1 What cannot be the reason an edit wins [proved]

Every edit is a point of the space a full fine-tune searches, and a rank-r edit at LoRA's sites lies in the LoRA class. So the best reachable J is at least as high for G. An edit can win only if (i) n is too small to find that point, (ii) the loss on demonstrations is not the closed-loop objective, (iii) the trained sites exclude the needed one (connector, embedding rows, appended units), or (iv) the trained Δ moves protected behaviour.

### 2.2 The candidate ingredients

| ingredient | verdict |
|---|---|
| Data-processing inequality | Accept as bookkeeping, reject as a predictor. π* → (θ, U, K, S) → Δ is a Markov chain, so I(Δ; π* given θ, U) ≤ \|K\| + \|S\| [proved]. But the image already holds the object position, and K holds the rest: a token alignment for M2 (about 80 bits), an alias and a scene pairing for M4 (about 50 bits), a 7-number pose for homing. "No same-state teacher, so no information, so not repairable" is the reasoning that failed on robot pose. |
| V-information | Accept as the definition of "usable". For a class V of reachable policies, H_V(A given O) = inf over π in V of E[−log π(A given O)]. Classes nest (closed-form edits ⊂ any Δ), so H_V falls as V grows [proved]; the difference is the edit's compile error. Limits: it is open loop, and without demonstrations the target actions exist only as a teacher's actions. |
| Rate–distortion | Refine. The rate that matters is external bits given θ, not weights changed. Rank 1 equals rank 16 on camera; M4 is saturated from 0.1% to 2.6% of weights; M2 stays in one band at fixed size. |
| Skill exists | Accept as the first axis, measured as the teacher's success J_T over a wider teacher class than we first used. |
| "Edits remove obstacles, they do not add abilities" | Refine. Edits *select* among behaviours the frozen policy already has. They also *build* what a designer can write over readable variables (blog: car 0/256 → 1,024/1,024 with 3.5% of weights; Breakout from zero weights). They cannot build on a variable that cannot be read. |
| Description length | Accept as an upper bound only. Given the mechanism, rank is exact: keys moved × sites (M2: 17 tokens × 4 layers = 68; M4: 32 patches + 2 rows = 34). The shortest edit is not computable. |
| Readable / writable | Accept. The second axis, and the most exact part (B2, B3). |
| Closed loop | Accept in one form: what compounds is the edit's deviation from its teacher, over the replans where the edit acts (B1, Q4). |

### 2.3 Four quantities and their bounds

**Q1. Teacher success J_T.** An internal teacher is a policy π_T = π_θ∘T that receives x's own observations. T comes from three classes: T₀, an input substitution at the same state (clean view, trained wording, trained scene); T₁, a write that is a function of readable variables; T₂, a short sensed movement into trained states, then the frozen policy (homing). J_T is the best J(π_T; x) found.

*B1, pinning [proved].* Take the teacher an edit implements. Let ε_t be the total-variation distance between the edited policy and π_T at replan t, averaged over the states the teacher visits. Then

    | J(π_{θ+Δ}; x) − J_T |  ≤  Σ_{t=1..H} ε_t .

Proof: replace the teacher by the edited policy one replan at a time. Each replacement changes the trajectory's law by at most ε_t, and success is an event. Terms vanish where the edit is inactive. In raw nats (10³–10⁵ per chunk) the bound is vacuous: use it as structure, not arithmetic.

- An edit that implements its teacher scores what the teacher scores: not far below, and not above.
- Rising above J_T needs a deviation in the right direction, which must come from K, S or D_n [conjecture].
- Observed: every stronger or larger M2 edit stays in one band (a80: 22/40 on development over four noise draws, 10/30 held-out). The frozen policy under the trained wording scores 3/10, with the same main failure (release on the plate rim).
- Caution: 22/40 is above 3/10, not significantly (p = 0.29) and at other start states, and a80 also moved the trained wording from 3/10 to 5/10. If the gap is real, the edit is not a copy of this teacher and the ceiling does not apply. P1 in §4 tests it.

**Q2. Compile fraction ρ.** A single-site edit ΔW adds ΔW·h to the site's output, h being the site's input. Let c(o) be the change the teacher requires there.

*B2, linear compile [proved at one site; first order beyond it].*

    min over ΔW of E‖c − ΔW h‖²  =  (1 − R²) · E‖c‖² ,   R² = linear R² of c on h;   ρ := R² at the best site.

The compile is exact (ρ = 1 on the design frames) in three cases:
- T is a fixed linear operator on keys: a token-position shift is a rotary rotation R(d) (M2).
- c is a constant: one layout, one word (M4, R07).
- c is linear in a readable variable: proprioceptive error (homing, the R10 controller).

It fails when c depends on content non-linearly, as when a view change moves content across patches (camera). Then only gradient descent finds Δ: method I, still without demonstrations.

Measured limits (atlas). Four in-range late-layer neurons write about 3 cm of x, y or z per chunk; rx (gain 0.46) and the gripper do not write in range. Hand x/y reads to about 1 cm and "holding" at AUROC 0.85; plate position is not linearly readable.

**Q3. Separability Λ.** Let k be a target key at a linear site and p its component orthogonal to the span of the protected keys.

*B3a, price of retention [proved].* The smallest edit that writes change c on k and leaves every protected key untouched is ΔW = c pᵀ/‖p‖², with ‖ΔW‖_F = ‖c‖/‖p‖. The norm diverges as the target key approaches the protected span. Both wp1 edits have this form.

*B3b, selectivity [proved at the site].* For any ΔW and any output metric,

    (movement on target) / (movement on protected)  ≤  Λ = λ_max(C_0⁻¹ C_x),

with C_x and C_0 the second-moment matrices of the keys. Token rows have one-hot keys, so Λ is infinite for tasks without the token and 1 for tasks with it. The M4 name rows moved the two known tasks by 0.0 nats and, alone, took the original layout from 7/10 to 1/10.

*B3c, gated edits [model].* If a gate fires on target episodes at rate TPR and on protected ones at rate FPR, then J_x ≈ TPR·J_T and J_protected ≈ (1 − FPR)·J_0: the repair–retention frontier is the gate's ROC curve. Observed on M4, (swap, original) out of 10: (10, 0), (10, 1), (7, 2), (7, 1), (4, 6). The sum stays between 8 and 11 of 20: a nearly straight frontier, the mark of a weak reader.

Measured target/known ratios in nats: closed-form a80 300, bratio 15; internal-teacher LoRA 2.0–2.1; demo LoRA 1.25–1.43; robot-pose LoRAs 0.84–1.2. The frame banks differ, so compare orders of magnitude only.

**Q4. Exposure and tolerance [conjecture].** J_edit ≈ J_T · Π(1 − q_t) over the replans where the edit must act; q_t depends on error relative to contact tolerance, not on nats. M4 acts during one reach, then trained behaviour takes over: a 30% offline recovery gave 30/30. M2 acts at up to 52 replans, with centimetre tolerance at two grasps and two placements: an 80% offline recovery gave 10/30, an 8 mm state offset changed outcomes, and four noise draws of one edit gave 8, 4, 5, 5 of 10.

### 2.4 The training side and the crossing

For a well-specified model, excess error after N labelled chunks is about d_eff/(2N) nats [asymptotic; heuristic for LoRA]. With d_eff and the human-to-sampler noise ratio unmeasured, this puts the crossing anywhere from under one demonstration to hundreds.

What we observe is that training in our range is not limited by bits.
- The 157 robot-pose demonstrations contained the homing movement (servo to the demo start, then human actions) and did not help (33/60 vs 26/60, n.s.). A gated adapter distilled from that movement alone did (36/40 vs 23/40, goal suite).
- On camera, 19 demonstrations tied the arm without demonstrations (31–34 vs 35–39 of 60; frozen 22).
- Demonstrations pull toward the human's actions on all frames: clean-frame movement 4,350–5,930 nats, against 2,100–2,500 for the internal teacher.

These are reasons (ii) and (iv) of §2.1. No bound we can prove predicts n*.

*Crossing condition [from B1 and B3, given the training curve J_G(n)].* On the target alone, n* = min{n : J_G(n) > J_T − Σε_t}; if J_T ≈ J_0 there is no crossing and training can only tie. On the target plus a colliding protected task, n* is the first n at which training passes the gate's ROC frontier.

## 3. The map

Two axes, both measurable before any edit. J_T: is the behaviour already there, and how reliably. R: can the variable the fix depends on be read and written at a site (ρ for the fix, gate AUROC for retention; R = 1 for constants).

```
 R = 1 |  BUILD                          |  EDIT
       |  a designer writes the circuit; |  closed form reaches J_T with 0 demos;
       |  training wins when demos are   |  training can only tie
       |  cheaper than design            |
       |  blog car, Breakout · R10       |  one word (R07) · Qwen loop · M2 routing
       |                                 |  M4 on target · homing (closed form untested)
       |---------------------------------+------------------------------------------
       |  DATA                           |  DISTIL
       |  demonstrations or a new reader;|  gradient without demos ties demos;
       |  edits plateau at J_T           |  closed form falls short, or replaces
       |  Gemma · M2 above its teacher   |  camera, noise · free paraphrase (R02)
       |  arbitrary object moves         |  M4 with the original layout kept
 R = 0 +---------------------------------+------------------------------------------
        J_T ≈ J_F                                                         J_T ≈ J_0
```

| case | J_T | R | regime | observed | predicted? |
|---|---|---|---|---|---|
| Camera shift | clean twin view (rate not logged in the limit run) | low | DISTIL | without demos 35–39/60, demos 31–34/60, frozen 22; rank-insensitive | The rule was derived from this case; the tie and the rank-insensitivity are consistent, not predicted. |
| Robot start pose | T₀: none. T₂: 22/24 | high (proprioception) | scored DATA; is EDIT/DISTIL | demos up to 157 and self data n.s.; homing adapter 36/40 vs 23/40, repeat 38/40 vs 18/40 | **No.** The pre-registered "not repairable without data" was falsified: we searched T₀ only. Adding T₂ repairs the theory after the fact; the failure of 157 demos is explained only post hoc. |
| Rewording, M2 | 3/10 (trained wording, other start states) | routing 1; rim placement none | EDIT up to J_T, then DATA | 10/30 vs 0/30 at 0.09%; plateau; a proprio-gated rim circuit has nothing to read | No prospective prediction. The backfilled guess (lexical, 10³–10⁴ weights) was wrong on mechanism and, by 40–400×, on size. The plateau fits B1 in hindsight. |
| Moved object, M4 | 10/10 (neighbour skill in that slot) | fix 1 (a constant); scene gate weak | EDIT on target; DISTIL for retention (untested) | 30/30 vs 0/30 at 0.66%; original layout 7/10 → 0/10; no closed-form variant keeps both | Prospective. Repairable: yes. Unsafe on the original layout: yes. Size ≤ 1,920 weights: no (rows alone 2/10; 1,500× more needed). |
| Qwen looping (blog) | high: completed answers were correct, 93% were cut off | high (one direction, 64 columns × 2 layers) | EDIT | 10.6 → 60.4% | Retrodiction. The task prompt named the pathology. |
| Gemma (blog) | ≈ J_F: no input under which it does the maths | – | DATA | 6.8 → 7.0–7.7%; hold-out +0.7 ± 0.5 and −0.1 ± 0.5 points | Retrodiction. |

Steering programs with an outside object finder (R17, 100/100 on moved objects) are not weight edits. They show that the motor ability exists and that the missing piece is the reader: the R axis, not the J_T axis.

Prospective record: one wrong (robot pose), one right on regime and collateral but wrong on size (M4). Size is predictable only once the mechanism is known (rank, §2.2).

## 4. Measuring the axes, and one experiment

| axis | how, with what we log | cost |
|---|---|---|
| J_F, J_T, J_0 | `scripts/repair_check.py` (F, T, same-state flag) and the reachability test of `MODES.md`; for wp1, `p2/runs/dev_*_none/census.json`. Write J_T with its interval before editing. | 20–40 episodes |
| required dose | nats from the frozen chunk to the teacher's chunk on the 32-frame bank of `LIMIT_METHOD.md`. So far: designed edits under 10⁴ nats scored 2/20, above it 177/310; equal-size random controls 2/50. | one offline pass |
| ρ | recovery statistic and E42 in `p2/offline`. Ceiling for any single-site edit: cross-validated ridge R² of the teacher's site-output change on the site input, from saved activations. | CPU |
| reading, writing | `ATLAS.md` A–D: probe R² or AUROC; gain at ≤ 4 RMS against the displacement the teacher needs per replan (M4 44 mm, M2 10 mm). | logged |
| Λ, gate AUROC | generalized eigenvalue of key covariances, target against protected, at the site. Proxies: `nats_target/nats_known` in `LIMIT_LOG.jsonl`; target/clean in `fisher/distances.json`. | CPU |
| exposure, external bits | replans where the edit is active and contact events (census); constants in the recipe and simulated episodes (`dev_n`). | logged |

**Experiment X1: a crossing table on M4, with a ceiling check on M2.** The edits stay frozen as they are. About 600 episodes and five LoRA runs: roughly three hours with one simulator job at a time (the driver ran M4 at 9 episodes per minute, M2 at 1.4).

*Stage 0, no training.* Run the frozen policy on the M2 scenes with the trained wording substituted, at the same start states, held-out, two noise draws. This is J_T. Run a80 on the same 60 rollouts.

*Stage 1.* M4, 30 held-out episodes per cell, scored on the swap (S) and on the original tomato-sauce layout (O). Arms:
- E: bratio, and the gated variant bugw;
- G: LoRA rank 16 (vision, VLM and expert; 2,000 steps) on n ∈ {1, 4, 16} scripted swap demonstrations plus n original-layout demonstrations;
- G, swap only: one LoRA on 16 swap demonstrations;
- I: one LoRA distilled from two internal teachers, bratio on swap scenes and the frozen policy on original scenes (16 episodes each, no demonstrations);
- bratio on a task that shares one edited token ("sauce": the bbq sauce task) and on one that shares none.

Predictions, written on 22 Dec before any of these runs:

| # | prediction | refuted if |
|---|---|---|
| P1 | J_T(M2) lies in 0.25–0.55 and a80 is within 0.15 of it | a80 exceeds J_T, paired one-sided p < .05 (the ceiling fails: the edit did more than copy its teacher) |
| P2 | On S alone the edit never loses: LoRA n = 1 gives ≤ 20/30; n = 16 gives ≥ 25/30, a tie | LoRA with n ≤ 4 reaches 27/30, or n = 16 stays under 20/30 |
| P3 | Every closed-form variant has S/30 + O/30 ≤ 1.25 | a closed-form variant without a new reader reaches 1.5 |
| P4 | G on both layouts crosses that frontier between n = 1 and n = 16: sum ≤ 1.25 at n = 1, ≥ 1.4 at n = 16 | sum under 1.25 at n = 16 (no crossing), or 1.5 already at n = 1 |
| P5 | I crosses it too (sum ≥ 1.4): where R is low the solver matters, not the demonstrations | I ≤ 1.25 while G at n = 16 ≥ 1.4 |
| P6 | G on swap demonstrations only also loses the original (O ≤ 12/30): the collision is in the inputs, not in the method | O ≥ 20/30 |
| P7 | bratio drops the one-shared-token task by ≥ 4/10 and leaves the no-shared-token task within 1/10 (B3b) | no drop |

P2 and P4 locate the crossing along n at fixed separability; P3, P6 and P7 along separability at fixed method. P5 separates information from solver. P1 tests the ceiling. A repeat over tasks spanning J_T would trace n*(J_T).

## 5. What cannot be made exact

- **The shortest edit.** Minimal description length is uncomputable; a found edit is an upper bound. "No edit exists" is always relative to the classes searched. That is how the robot-pose prediction failed, and it can fail again with a new teacher class. For the same reason J_T is only a lower bound on what the frozen policy holds.
- **Success from per-step error.** Contact makes success discontinuous in the action. B1 is true and vacuous at measured nats, because nats are scaled by sampling noise, not by task tolerance. Offline recovery does not even order our two cases (30% → 30/30; 80% → 10/30).
- **Bits.** Mutual information with "the correct policy" needs a prior over tasks. We can count a designer's constants; we cannot compare them exactly with the mostly redundant bits of a demonstration.
- **Training.** There is no usable generalization theory for a LoRA at n = 19–157 in closed loop. n* can be located by experiment, not derived.
- **Linearity.** B2 and B3 hold at one site and to first order beyond it. Real edits are large: the four M2 layers alone move 34k, 9k, 1k and 0.5k nats, and together 117k.
- **Power.** With 10–60 episodes the intervals are ±0.15–0.3. The camera "tie" is p = 0.35, not a shown equivalence. Choosing among 7 simulated candidates on 10 episodes adds up to ±0.5 (Hoeffding with a union bound): a80 went from 8/10 to 10/30.
- **Scope.** One model, one benchmark. The two robot-pose results are on different suites. The blog runs were pointed at the answer by their prompt.
