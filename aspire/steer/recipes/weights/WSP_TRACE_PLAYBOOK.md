# WSP trace playbook: how the model programmed weights, and the SmolVLA equivalent

Sources: the public logs of the Weight-Space Programming blog (Takehi et al. 2026), read as data. The main source is `exp8_math_runs_p50c_readable_trajectory.md` (10,177 lines, read in full); `L####` means a line in that file. Also read: the exp8 README, prompt, passes, explanations, notes and final answer; the exp4 README and answer; the exp6 README, message, t001, t004, t009 and final answer. Pass numbers count only the passes that were charged. There were 69 requests in all, and 19 of them failed and were not counted (`passes.md`).

## 1. Exp8 (Qwen3.5-0.8B, 50 passes): the sequence

**Look at the failure first (passes 1–3).** The model's first hypothesis, before it had any data: *"math failures may concentrate in repetitive reasoning driven by a small set of late-layer MLP features"* (L16). The prompt itself named repetition as an in-scope target; see §6. Pass 1 was one generation of the original model on 96 practice problems, with activations saved at layers 4–24 (L70). Result: 11 of 96 correct and 85 cut off at the token limit. Conclusion: *"the dominant failure is a long-reasoning attractor, not arithmetic errors: 85/96 outputs were cut off and every completed answer was correct"* (L134). It then read the start, middle and end of failing texts (L198–204) and saw the same sentence looping verbatim (L238–244).

It contrasted correct with failing generations (L208–213) but did not rely on that contrast: correct answers come from easier problems, so the contrast is confounded. Instead it **wrote 4 matched pairs by hand**: the same problem and the same opening calculation, followed either by a productive check or by a sentence that repeats three times (L288). One teacher-forced pass read all eight texts. It caught a template bug (the chat format inserted an empty think block) and re-ran the pass with raw text (L923). The contrast direction, repetitive minus productive averaged over the last ~36 tokens at each layer, had cosine 0.60–0.73 with the noisy contrast from the generations (L569–573). That agreement was its evidence that the hand-written pairs captured the real failure.

**Localize where it lives.** For each layer it split the growth of the contrast along the direction into an MLP part and an attention part (L912–914). The two biggest jumps were at layer 15 (block growth 0.472, MLP share 0.263) and layer 19 (0.530, MLP 0.250) (L950, L954). Both are full-attention layers. It scored every MLP unit by (activation difference) × (the unit's down_proj column projected on the direction) (L549–554, L903–910). The top writer was neuron 11 in layer 19, by a wide margin (L958).

**Causal ladder, smallest edit first.**
- Pass 4 zeroed that one neuron: +6.25 ± 4.35 points on 32 problems (L1021–1024).
- Pass 5 removed the direction from L19's whole MLP output: W' = W − α·u(uᵀW), a 3.4% change (L1061, L1079). Same +6.25 points.
- Its next hypothesis: *"repetition is maintained by amplification at both layers 15 and 19"* (L1586). It applied the edit at both layers with α = 1 (L1590).
- That edit was measured four times on the same 32 problems (+9.4 and +15.6 points; see §6). The model then noticed the problem itself: *"all six comparisons reused the same problems, so that gain is exploratory rather than confirmed"* (L2530).
- Pass 10 tested α = 1 on 128 new problems: +24.2 ± 4.0 points, 32 rescues against 1 loss (L2799–2804). Rescued answers still had a median of about 8,000 tokens, so the edit was not just cutting thinking short (L2902).

**Dose and edit form.**
- α sweep on a fixed set of 64 problems × 4 samples: α = 1 gave +12.5, α = 2 gave +24.6 (L2986, L3136).
- α = 2 on fresh problems: +34.8 ± 3.5 (L4711–4716).
- α = 3 on a set already used: +39.8, but more finished-wrong answers (L4932–4936).
- Before testing α = 4 in generation, it checked it with teacher forcing (TF). For that it built a **transfer probe**: 6 new subjects, each with a productive and a repetitive continuation, plus 2 controls where thinking closes too early (L4027–4066). It measured log-prob changes on the branch tokens only (that is, the continuation's own tokens).
  - Repetitive tokens: −0.024 at α = 1, −0.049 at α = 2, −0.104 at α = 4.
  - Productive tokens: +0.002 to +0.005.
  - Early-close log-prob: still about −19 (L5516–5519).

**Choosing the 64 columns.** It scored each column by (u·W_col) × (activation contrast on the original 4 pairs) and kept the top 64 per layer (L4433–4446). The top 64 held about 50% of the positive writing mass, and 55 of L15's top 64 (36 of L19's) were also top-64 on the new contexts (L4477–4478). Restricted to those columns, the 64 units carried about 91% and 98% of the contrast while holding only 50% and 40% of the edit's weight norm (L6278).
- At a 16k-token cap, the full edit and the top-64 edit at α = 4 gained the same +26.6 points. The full edit had 10 whitespace-tail failures against 2 for top-64 (L6734, L6743). It chose the narrower edit.
- It raised top-64 to α = 6: TF on repetitive tokens −0.103, productive −0.009 (L6918). Generation: +43.75 points on 64 problems (L6996).
- Broader controls (useful repetition, self-correction, closing thinking at the right time vs too early): small cost of −0.009 on productive tokens (L7367).

**Rejected alternatives and why.**
- One-neuron ablation: too weak.
- Layers 12–22 at once: the code never ran (L1155).
- A direction built from identical repeated spans only: designed but never tested (L1974).
- Attention heads L15h7 and L19h5, which put about 30% of their attention on the next-token position in the previous repeat (L3537–3546). Halving them lowered repetitive tokens only to −0.031 and also hurt productive ones, so they were removed as less selective (L3974).
- A norm-matched random direction orthogonal to u (L5050–5069): repetitive tokens +0.010 in TF (L5757) and +1.56 ± 3.5 points in generation (L5829–5832).
- Layer isolation: L15 alone gave −0.081, L19 alone −0.034, so both sites are kept (L6111, L6270).

**Freeze, then confirm (passes 33–50).** It saved a backup of the weights (L7441), committed to a schedule of 16 batches of 64 never-used problems and recorded the schedule's hash (L7795–7818). After that it only measured, checked the tensor hashes, and looked at regressions (*"Do not ignore regressions"*, L8672). Final result on 1,152 practice problems: 10.6% → 60.4%, with 579 rescues and 5 losses.

## 2. Exp4 and exp6

**Exp4: Kinetix car, one shot, no tools.** It read the embedding weights. Unit 116 sums horizontal velocity from the body and wheels, and two head rows oppose "off" and "drive". From that and one recorded episode it diagnosed a throttle/coast controller that stalls on the ramp and never samples reverse. Its choice: *"I will retain the learned network except for a small isolated control path"* (answer.md).
- It took over 3 embedding units and 6 units per layer, zeroed their rows and columns, and fed them 3 inputs: body x, body x-velocity, wheel x.
- Large biases (−200 to −876) turn the units into hard thresholds. Logit margins of ±100–200 beat the sampling noise.
- The override releases control once the wheel's x passes 0.95, and bias offsets cancel the override's outputs while it is off.
- Result: 51 edit statements, 3.5% of weights, 1024/1024 successes. The answer itself says the fix was *"not a simulated or verified result"*.

**Exp6: Go from zero weights.** In t001 it wrote the whole network as a parametric design script (about 20 named coefficients): channels that copy the board, local liberties, liberties propagated through connected stones (gates with constants of 20 to 2500), atari and self-atari, capture and rescue, eyes, territory and a position prior. Feedback came from 47 games passes and 3 positions passes.
- t004: Go-rule code (no network calls) counted "capture available / taken / missing from top-5" and "≥3 stones lost after an earlier atari".
- t009 retuned the named coefficients (capture 9 → 24, eye 11 → 16, temperature scale 1 → 1.8) and added liberty propagation that reaches further.
- Scores: 54% with 0 passes, 84% / 81% with 50 passes.

## 3. Recurring moves

1. **Count the failure categories before forming a hypothesis.** Go after the largest one you can explain (85/96 cut off; exp4's trace; exp6's capture counts).
2. **Build matched pairs that share a prefix.** Hand-write the good and bad branch from the same state (L288), then check the pairs against the real failures (cosine 0.6–0.7, L569).
3. **Split each layer's contribution into MLP and attention** to pick the sites (L935–958).
4. **Rank writers by (activation contrast) × (output column · direction).** Then keep the top k that hold about 90% of the contrast (L4446, L6278).
5. **Climb an edit ladder:** one neuron → rank-one direction removal → more sites → restrict columns → raise α.
6. **Remove, don't add.** All edits subtract a direction (W − α·u(uᵀW)). Exp4 adds a path but keeps the learned one.
7. **Use cheap dense probes before costly rollouts:** teacher-forced branch log-probs, measured on branch tokens only (L5468).
8. **Check selectivity three ways:** the productive branch, an early-termination control, and the side failure mode (whitespace tails).
9. **Use the controls the field expects:** a norm-matched orthogonal random direction, each layer alone, and the head alternative.
10. **Measure each edit as a paired comparison within one pass,** never across passes (L3088).
11. **Keep exploration and confirmation separate:** reserved splits, a frozen hash, a precommitted schedule.
12. **Keep a notebook that survives restarts,** with the exact plan written before each pass (L3178–3192).

## 4. Budget accounting (exp8, 50 counted passes)

| Use | Passes | Count |
|---|---|---|
| Diagnosis / localization | 1–3, 13 (attention) | 4 |
| Small generation screens, same 32 problems | 4–9 (6–9 all the same edit) | 6 |
| Dense TF mechanism, selectivity and control probes | 14–18, 21, 22, 24–26, 29, 31, 32 | 13 |
| Exploratory generation (dose, variants, random control) | 11, 12, 20, 23, 27, 28, 30 | 7 |
| Mid-run independent confirmation | 10, 19 | 2 |
| Frozen confirmation | 33–50 | 18 |

The final edit was settled by pass 32; the last 18 passes only confirmed it.

The exp8 README reports the other two budgets:
- 10 passes: a rank-one loop removal in 30 matrices across layers 8–22 at α = 1.5 → MATH-500 12.3%.
- 25 passes: L15 head 7 switched off → 14.1%.
- 50 passes: 48.1%.

The 25-pass run kept the same head that p50c had tested and rejected. The README lists these results without explaining them, and the p10/p25 traces are not in the files read.

## 5. Translation to SmolVLA

| Move | SmolVLA operation |
|---|---|
| Failure census | Frozen rollouts with `--trace --save-obs`. Label each failure: freezes, reaches the wrong object, reaches the trained location, wrong order, grasp fails. |
| Matched pair, shared prefix | **A:** the same saved observation run with the trained instruction and with the reworded one: identical inputs except the tokens, which is cleaner than exp8. **B:** the same moved-object observation with two target chunks: the frozen chunk ("repetitive") and a chunk from the earlier knob-steered successful run ("productive"). |
| Teacher-forced log-prob | Flow-matching error of a given 50-action chunk: for fixed noise ε and t ∈ {the 10 steps}, ‖v_θ(x_t, t \| obs) − (a − ε)‖². This is a forward pass, not training. Also the output-chunk distance to the reference chunk. |
| Divergence point | The first episode step where the two chunks differ beyond the noise floor (repeat with different seeds). Within a chunk, the first action index and which of the 8 action features. Within flow, the earliest step whose velocity differs (early steps usually set the mode). |
| Block growth | For each VLM layer at the instruction tokens, and each expert layer per flow step: project the change in the residual contrast onto self-attention, cross-attention (odd layers) and MLP output. |
| Writer ranking | Contrast of SwiGLU activations × (down_proj column · u). For B, use the existing autograd signatures on the 8 action features directly as the "write" term, ranked together with the observation contrast. |
| Edit | Projection over the top-k columns: W_down[:, S] −= α·u(uᵀW_down[:, S]). For A, u = the wording-difference direction in the VLM layers where it grows. For B, u = the expert direction carrying the memorized location of the object in its trained position, removed from L12–15 writers. Exp4-style alternative for B: appended SwiGLU units that turn on while reaching and far from the object, read a visual location feature from a closed-form probe, write hand translation, and turn off near the object. |
| Selectivity | Saved obs from libero_object task 0 and libero_10 task 4 (trained wording): chunk change must stay ≈ 0. "Early close" analog: gripper toggles too early and the stop/idle rate. |
| Controls | Norm-matched random direction orthogonal to u, wrong sign, each layer alone. These are required by BRIEF.md. |

**What counts as a pass.** One pass = either one paired simulator job (≤10 episodes, one task, frozen and edited on the same seeds) or one batched offline sweep. Offline passes are cheap; do not ration them. Development episodes are 0–9. Use 10–19 as the reserved confirmation split. Never run episodes 20–49. Run one model in memory at a time.

**Protocol A: reworded instruction (50 passes).**
- P1–2: simulator runs, frozen policy on episodes 0–9 under the reworded and the trained wording, with `--save-obs`.
- P3–6: offline. Run both wordings on the same saved observations; find the divergence step and its features; replace reworded words one at a time to find which tokens carry the failure; decompose per layer.
- P7–14: offline. Candidates: one neuron, then full projection, then top-k, with α ∈ {1, 2, 4, 6}. Score = distance from the trained-wording chunk plus selectivity on the other tasks.
- P15–18: offline controls (random direction, wrong sign, single layers).
- P19–24: 3 candidates in the simulator on episodes 0–9, paired with frozen.
- P25–28: the known-task check (libero_object task 0, libero_10 task 4 trained wording).
- P29: freeze the edit and record its hash.
- P30–35: confirm on episodes 10–19. Keep the rest as slack for failed jobs.

**Protocol B: moved object (50 passes).**
- P1–2: simulator runs, frozen policy and the knob-steered run, with `--save-obs`.
- P3–8: offline. Flow-matching errors of the steered vs frozen chunks; divergence step (expected: the first reach chunk); expert block growth in L10–15.
- P9–16: offline. Remove the prior direction from the 4–8 known writers plus the top-k, with an α sweep. In parallel, try appended gated units (the exp4 path).
- P17–20: offline controls.
- P21–28: simulator exploratory runs, then the known-task check.
- P29: freeze the edit.
- P30–35: confirm on episodes 10–19.

There are only 3 verification runs: spend one per frozen target, and keep one in reserve.

## 6. Limits on the blog's claims

- **The task was pointed at the answer.** The prompt names the target: *"if the model often fails because it repeats itself and never finishes, finding and fixing what drives that repetition counts"*. It also prescribes the method: diagnose first, localize causally, test dose-response, compare paired on the same problems, confirm on held-out problems.
- **Experimenters intervened mid-run.** They sent notes on pass size (L2753), tool corrections including batching randomness and the exact evaluation prompt (L3088), and the "EXPLAIN EVERY STEP" rule (L1685).
- **Passes were wasted.** Blocks sent back for missing explanations were replayed: passes 6–9 measured the same edit on the same 32 problems. The model's own explanations for those passes describe a layer-19-only edit while both layers were installed (L2160 vs L1660–1662).
- **The infrastructure was unreliable.** 19 requests failed, mostly at vLLM start-up, and there were 3 kernel restarts. The failures pushed the run toward TF probes, which is how the top-64 refinement came about. That path was partly luck.
- **The selection evidence was thin.** The direction comes from 4 hand-written pairs. α and the top-64 choice were picked on problems already used. Top-64 at α = 6 had one 64-problem generation (SE 6.6) before it was frozen. The full α = 4 edit was never run at 32k tokens.
- **The base model was pathological.** 93% of its MATH-500 answers were cut at the limit, so most of the gain is fixing truncation: 576 of 579 rescues were answers that had been cut off. The authors ran a follow-up on Gemma, a model that does not loop; it is not in these files.
- **Side effects remain.** Finished-wrong answers rose from 6 to 187, finished-without-answer from 1 to 58, and 51 answers now end in a whitespace tail. Practice accuracy was 60.4%, against 48.1% on MATH-500.
- **Exp4 is one run.** It was unverified by design, and its success is reported as such.
