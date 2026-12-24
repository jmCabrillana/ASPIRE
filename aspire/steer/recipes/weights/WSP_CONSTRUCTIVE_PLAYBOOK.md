# Constructive weight programming: playbook from the Weight-Space Programming traces

Source: github.com/RikiyaT/lm_understand-logs (blog: rikiyat.github.io/blog/weight-space-programming). Downloaded as data only into
`T = /home/jm/.claude/jobs/5ae278e5/tmp/wsp_traces2/`; nothing was executed. Paths below are relative to `T`; "L" = line number
(for exp6 code, line inside the single `code` string of `runs/budget_0/tool_calls.jsonl`). Things marked **(my reading)** are my
inference from the numbers, not stated by the authors. Not downloaded (so unchecked): exp4 `prompt.txt` (index to feature map),
exp3/exp7 per-turn transcripts beyond the READMEs and final answers.

Writer model in all runs: gpt-6-astra via Codex, tools off, work only through harness blocks (exp5/exp4: none at all).

## 1. Per experiment

**Exp5, write MinAtar nets from scratch, one reply, no tools, no feedback** (`exp5_write_from_scratch/README.md` L1-48).
Given: game rules + the game's exact source file, input/output spec, net 600-32-32-6 tanh with all weights 0, an "edits" language
(`W1[a:b:s, j] = [...]`). Built (`runs/breakout/reply/answer.md`):
- Breakout, 92 statements, 815 nonzero of 20,486. Units 0-3 = landing-column error for {descending, ascending} x {right, left}:
  ball-cell tables per row (L11-69, wall reflections folded in, "F(x+8)") minus 0.02 per paddle column (L6-9). Unit 4 = horizontal
  direction = ball column x 10..170 minus trail column x 20..180 (L71-90), unit 5 = vertical direction from row weights 10..90 with
  trail negative, bias 5 (L92-111). Both saturate tanh to +-1. Layer 2: four left/right pairs,
  `W2[k,2k:2k+2]=[-1000,1000]`, direction flags +-200, `b2[0:8]=-415` (L113-120). Output `W3[even,left]=W3[odd,right]=30`,
  `b3=[0,90,-100,90,-100,-100]` (L122-125).
- Asterix (`asterix/reply/answer.md`): `b1[:]=-8` hard thresholds, one-hot player-row-conditioned hazard blocks (L1-41), signed
  distance codes (L43-53), safety penalties `W3=-80`, `b3=[17,-1000,.15,-1000,-.69,-1000]` (L125) killing left/right/fire.
- Seaquest (`seaquest/reply/answer.md`): row indicators `b1=-6, W1=6` (first 20 lines), row-gated candidate units `W2[row,cand]=10`
  (L65-93), diver-attraction kernels 0.6/0.45/0.34/... decaying ~0.75 per row (L95-126).
Feedback: none. Result (`eval/minatar_eval.json`, 1,000 episodes): Breakout **517.4** vs best PPO 25.3 (500M steps); Seaquest 53.1 vs
88.9 (best of 3 seeds; other seeds 4.4-7.5); Asterix 53.2 vs 55.2. Cost: 20-29k output tokens, 500-583 s. Failures: two replies had a
list syntax the first parser rejected (README L70-75), fixed in the reader, not in the answer.

**Exp6, 1.48M-weight Go net (243-512x6-82 ReLU), zeros at start** (`exp6_go_from_scratch/README.md` L7-39). Given: pgx rules, spec,
Python sandbox (`harness/sandbox.py` L1-8, 14-44: `SHAPES`, `load/save`, index helpers, bwrap, 900 s), up to 120 runs, a budget of
0/10/25/50 "passes" (play 128 games vs practice opponents, or run the net on <=256 positions incl. activations). Rules forbid
training, search, and running the net outside passes. Result (README L60-67): win rate vs hidden PPO s0/s2 = 54.1/54.9 % (budget 0),
72.9/60.0 (10), 76.0/62.3 (25), 84.0/80.8 (50); vs same-size PPO budget 50: 74.2/70.0/78.5 %.
- Budget 0 = ONE python run, 336 lines, 34,190 nonzero weights, never ran the net (`runs/budget_0/tool_calls.jsonl`).
- Budgets 10/25/50: 17/30/39 python runs, 28/56/90 turns, 29 min / 57 min / 3 h 52 (2 h 15 of it an infrastructure pause, README L54-56).
Failures it found by feedback (budget_10 `turns/t008-t018`): repetition-rule losses (`end_repetition`), over-confident moves with no
capture/save (605 flagged, `t012/prompt.txt`), large-group self-atari, too-early passes, empty-board opening.

**Exp4, repair a trained Kinetix car net** (`exp4_fix_car/README.md` L1-58). Given in one 577k-char message: scene, rules, all 171,664
rounded actor weights, 256-episode failure result. Built (`runs/oneshot_repair/reply/answer.md` L7-65): a private 6-unit path in the
width-128 stack. Taken-over units get rows and columns zeroed first (`embed.W[:,6:9]=0`; `actor0.W[6:9,:]=0` so the old net ignores
the new inputs; `actor0.W[:,122:128]=0`; `actor1.W[122:128,:]=0` so the old net cannot read the new units). Three private input lines
`embed.W[52,6]=embed.W[54,7]=embed.W[234,8]=1`, `embed.b[7]=11`. Step units `actor0.W[6,122..124]=80`, `b=[-200,-248,-304]`
-> thresholds 2.5 / 3.1 / 3.8 (the 3.8 is the "switch to full drive left" in L67); `b[125..126]=-876,-760` and `W[8,127]=80, b=-76`
(threshold 0.95 = the release test, L70). Then +-10 weights with biases `[0,-10,-10,30]` build AND/NOT (actor1-2), +-10 pass-through
on actor3-4, head rows `[-100,-100,200]` and `[-100,200,-100]`, `actor_head.b += [-200,100,100]` (L60-64). No feedback,
"not a simulated or verified result" (L5). Result: 0/256 -> **1,024/1,024** success; 51 statements, 6,073 weights (3.54 %),
10,134 output tokens (9,146 reasoning), 413 s (`reply/run.json`, `eval/oneshot_result.json`).

**Exp1/2/3/7: read-only experiments, nothing built.** Exp1 which game (`exp1_which_game/README.md` L28-33): 4/4 correct from 17k
weights, 1.7-1.8k output tokens, answers cite specific weights (`runs/pong/answer.md`). Exp2 diffusion: 3/3 shapes named, but all
drawn as outlines instead of filled (README L28-31). Exp3 (`exp3_language/README.md` L10-30): 6/6 corpora and the copy heads
right, with 6-11 python runs of pure linear algebra on weights, probabilities only 0.48-0.62. Exp7 sycophancy (`README.md` L1-5):
weights-only, 1 of 3 pairs right, i.e. chance (`eval/weights_only_1/summary.md`: "A is an arbitrary forced-choice"); with an
attention-pattern tool on prompts it wrote, 3/3 (L10 H2, L11 H2 attend to the proposed answer: 0.43 vs 0.006,
`eval/attention_tool/summary.md`/`final_answer.md`).

## 2. Construction primitives (with the arithmetic used)

1. **Hard threshold = large gain + bias.** exp4 `tanh(80*x - 304)` is a step at 3.8 (width ~0.01). exp5 Asterix `b1=-8` with tanh, weights up to 24.
   ReLU nets (exp6): `b = -thr - 64`, `+64` on the stone input, `+8` per liberty (code L132-140): the stone is a 64-weight AND input.
2. **AND by saturated sum with a bias just below the sum.** exp5 Breakout: two +-1 flags x 200 give 400, bias -415, so margin is -15 and the
   comparator `+-1000*err` flips at |err| = 0.015 (<1 column); if either flag is wrong the pre-activation is about -415 +- 200 (off).
3. **Exact stone-gated copy "(z, g) pair" (exp6, L177-223).** `z=relu((M+1)s + sum_e - M)`, `g=relu((M+1)s + sum_e - M - 1)`, M=481 then 2401:
   if s=0 both are 0; if s=1, `z-g=1` and `g=sum_e`. Evidence propagates through a chain one hop per layer, nonnegative, and "who is a stone" stays exact.
4. **Takeover of isolated units** (exp4): zero the incoming column AND outgoing row of units you reuse, wire only your lines, and zero the
   old path's read of your units. Keeps the original policy intact when your path is off.
5. **Logit margins vs sampling.** exp5: move logits 30, others -100 (sampling is from softmax). exp4: +-100/200 head weights. exp6: a global
   `temperature_scale` multiplies `out.W,out.b` (1.0 -> 1.5 -> 2.5, `budget_10/work/design.py` L155-156, config 2.5; also in budget_50
   final config). Masking: bias -1000 on forbidden actions (exp5 Asterix).
6. **Cancelling biases when off.** exp4: tanh resting value is -1, so `bias_j = + sum_i W[i,j]` over the resting units. Check: col0 `-100,-100`
   -> +200, bias -200 = 0; col1 `-100,+200` -> -100, bias +100 = 0; col2 `+200,-100` -> -100, bias +100 = 0 (I verified this; the authors only say
   "bias offsets cancel its inactive outputs", L71).
7. **Parametric design script with named coefficients** (exp6): `build(cfg)` fills zeros from formulas; coefficients in JSON (`capture, rescue, eye,
   self_atari, pass_base, temperature_scale, repeat_risk=80 ...`, `budget_50/work/final_policy_config.json`); every later change is a
   string patch of the previous script (`src.replace(...)`, `design_v2.py` ... `design_v8.py`), then new `config_vN.json`.
8. **Propagation through repeated layers**: one hop per layer, identity pass-through `W[k,k]=1` (exp6 `copy_globals`, L173-175; exp4 `W=10` on tanh).
9. **Tables, not learned values**: exp5 W1 rows are lookup tables (landing column per ball cell), exp6 distance kernels `(1.0,0.55,-0.65), (0.75,0.7,0.1)...` (L37-50).
10. **Global scalar units** (exp6 L78-79, L160-171): stone count, "ahead/behind" = own-opp +- 7.5 komi, carried through all layers; drive the pass logit.

## 3. Design process

- Exp5/4: no tools. Reasoning-only design, 17-26k reasoning tokens (exp5 summaries, `events.jsonl`): derive rule geometry (landing target after
  reflection, earliest brick bounce), choose thresholds with margins, "checking parser edits". The only checking was mental ("Validating bounce logic").
- Exp6 budget 0: one script; zero-test. Budgets 10+: loop of (1) edit design via patch, (2) games pass (128 games, per-opponent score, per-move top-5),
  (3) 1-3 python analysis runs on `games.json` (loss list, repetition endings with last 5 boards, `stats['noncapture_self_atari']`, confident-but-
  uncaptured moves), (4) one targeted patch with a NEW named coefficient (`first_center=20` for the empty board at `t009`, `crowd`, `triangle`,
  `capture_guard`, `support_adj`; `budget_10/turns/t006,t009,t012,t015,t018`). About 2 turns of analysis per pass; coefficients move by factors 1.5-3.
- Positions pass with `activations: true` = the unit test: budget_50 `turns/t005-t006` prints each layer's activation of the feature for the chosen
  move and its neighbours, to check the hand-built circuit. Budget_50 also validated the frozen net on 2,000 games before submitting
  (`work/final_validation_manifest.json`).
- Debug pattern: ablate nothing, instead find the specific wrong decisions and add a rule for them. Exp8's counter-example is section 4.

## 4. Gemma follow-up and sycophancy: edits where no pathology is obvious

`exp8_math/gemma_followup/README.md` L1-3, L36-42: Gemma 3 270M IT rarely loops (8.5 % cut-off). With 5/10/25/50 passes MATH-500 moved
6.8 -> 7.0/7.6/7.7/7.0 %; "no edit moved MATH-500 by more than about a point". Final edits: halve 64 MLP columns (L6-17); 1.5x four columns;
2x neuron 920 of L17; 1.1x L11 head 2 + halve 8 columns. HOLDOUT gains: g10b +0.72 pp (SE 0.49, 95 % CI -0.25..+1.68); g25b -0.10 pp
(SE 0.53) (`runs/g10b/final_answer.md`, `runs/g25b/final_answer.md`).
How the agent searched (`g25b/work_notes/notes.md`): correlate MLP-column activations with failure within problems (r only 0.10-0.14) ->
list 96 "failure neurons" -> causal test with a paired, same-problem pass (n=1,008 per model): removal -8.6 pp (L32), half-attenuation -1.9, 1.5x -1.6
(L43); head L11H0 ablation -16 pp with cut-offs 4 -> 29 % (L61), L11H0 x1.5 -4.3, L11H2 x1.5 -6.4 (L73), x0.5 -18.3 (L79). Lesson: associations
(failure-correlated) flipped sign under intervention; "removal" never helps when the component is part of normal computation; DEV/HOLDOUT freezing
kept it honest. Sycophancy (exp7): weight differences exist everywhere (all 18 MLPs, all 72 heads differ) but no reading of weights alone
located the behaviour; behavioural/attention probes did. Takeaway: **without a localized failure (loop, stall, wrong wording) there is nothing
for a small edit to remove or add; build only after a probe has localized the failure.**

## 5. Translation to SmolVLA (appended SwiGLU units in the action expert)

Existing machinery: `weights/apply.py` appends k units (gate `(k,in)`, up `(k,in)`, down `(out,k)`; **no biases**, L1-9,
17-24); `compiler/compiled_kb.py` L22-27 and `RESULTS.md` show a working two-unit "ramp" and a proportional-feedback circuit
(held-out 18/30 vs frozen 0/30). Expert MLP: `y = Wd( silu(Wg n) * (Wu n) )`, `n = RMSNorm(x)`.

**5.1 Arithmetic.** Let `n` = the normalized MLP input (read it by hook; its rms is the norm weight's scale, measure it).
- *Bias via a constant direction.* Since units have no bias, find `c` with `c . n = k ~ constant` on all saved frames (ridge of a constant onto `n`;
  `R["const"]` in the compiler). Then `g = r.n - theta*(c.n)/k` behaves as `r.n - theta`.
- *Threshold & scale.* Fit reader `r` (ridge/logistic on saved frames: "holding" from L3.741 / L5.861 / L5.1797 / L8.1555 AUROC 0.82-0.86, or
  better a linear combination read at the residual, as the compiler did at L4: R2 0.98 hand x). Put `theta` between the on and off distributions
  (loose gate beat strict: 14/20 vs 8/20, `RESULTS.md`), and multiply the whole gate by `a` so that on-frames give `g >= +6` and all known-task
  frames give `g <= -8` (silu(-8) = -0.0027; silu(-6) = -0.015; the negative lobe peaks at -0.278 near -1.28, so never leave off-frames at |g|<4).
- *Ramp / clip.* Two units: `silu(g)*u` and `-silu(g - T c)*u` with `T`~4 produce `[relu(g)-relu(g-T)]/T * u`, a 0..1 gate times `u`
  (compiled_kb L30-33). `u` = a constant direction (value `k`), so `a_on = 1`.
- *AND.* Within a unit the product `silu(gA)*uB` is not an AND (uB negative gives a negative output). Do the exp6 move: unit 1 (layer l) writes a clipped
  indicator `I_A in [0,1]` into a spare residual direction `d`; unit 2 (layer l+1 or later) has `g = rB.n - thetaB + M*(d.n) - M` with M above the range of
  `rB.n - thetaB` (exp6 M=481, exp5 -415 vs 400). Check `d.n` is not shrunk by the RMSNorm: measure its on/off values in `n` offline.
- *Write.* To move the commanded action `a_j` by `Delta` (normalized-action units), take `w = W_out[j,:] * w_final` (action_out_proj row times final
  norm weight), `u = w/||w||^2`, set the unit's down column = `Delta * rms_final * u / a_on`, with `rms_final` the measured rms of the residual at the
  layer you write (write in the last layers L13-L15 so later layers do not rescale it). Since flow matching integrates `v` over 10 steps (total weight
  1.0), a constant `delta v = Delta` at every step gives total shift `Delta` **(my reading; verify by the offline check below)**. Or reuse the atlas
  writers (L12-L15 translation/rotation, L0-L1 gripper/speed): use their atlas direction as `u` and measure Delta per unit activation.
- *Exactly off on known tasks.* Off condition is an inequality on data: `max over known-frames |silu(g)*u| * ||down col|| / rms <= eps` (eps ~ 0.01 of
  the action std). Enforce it with the margin above and verify with the unit test.

**5.2 Circuits.**
(a) *Stall / rim-landing corrector.* Conditions: `holding` (reader), `hand z above plate rim` (z is readable at L4, ~1.5 cm), `commanded motion ~ 0`.
There is no velocity input; read "commanded motion" from the action-token residual itself at layers >= L12 (the translation writers' read direction),
**(my reading, untested)**. Unit A: gate = clipped AND(holding, z > z_rim + 1 cm, |cmd| < small) writes `-z` motion (about the size the policy would
command when moving, 0.3-0.5 of std). Unit B, mutually exclusive: gate = AND(holding, z <= z_rim + 1 cm, stalled) writes gripper-open (atlas gripper writer
L0-L1: write at L1 or use its direction at later layers). Exclusive thresholds replace a state machine, because the net is stateless per chunk
(exp6 does the same: all "phase" logic is formulas of the current board).
(b) *Gated reach redirect for a moved object.* The compiled result says the object/plate position is not readable in the network; weights-only has no
runtime code, so the offset must be a constant baked per task: gate on task identity (instruction readable in expert cross-attn layers) AND phase "not holding,
reaching"; write `P(delta)` translation, then add the proportional term `K*(goal - read.x)*P[:,axis]` (feedback was essential: 1/20 -> 14/20; K=1-3 robust)
and a clip so it fades once the hand reaches the goal. Only valid if the new layout is fixed across episodes; otherwise it is a no-op.
(c) *Small from-scratch sub-controller.* 8-12 units, exp5-style: per mode m a clipped gate `G_m` (mutually exclusive thresholds on readable quantities:
holding, gripper gap, hand xyz) times `K (goal_m - read.x)` written along `P[:,axes]`; one hand-height table as in exp5's per-row tables. ~3*720*units numbers.
Keep the original policy underneath (exp4 pattern); the controller only adds when its gate is on.

**5.3 Offline unit test (before any simulator run)** using `library/weights/core.py` on `outputs/rec/n10`:
1. Build with a named-coefficient script (exp6 pattern: `build(cfg)`, patch, `cfg_vN.json`).
2. Gate test: histogram `g` for on-frames (hand-labelled phase) and all frames of the 10 known episodes of libero_object task 0 and libero_10 task 4;
   require 0 off-frames above 0, report on-rate and false-positive rate (compiler: on in 93 % of on-chunks, 31 % false positives late was fine).
3. Isolation test: with the unit, run the full policy offline on known-task frames; require action change <= eps on 100 % of frames (frozen vs edited).
4. Write test: force the gate on, measure `d action / d unit activation` along the intended axis and off-axis leak (should be <10 % of the on-axis).
5. Closed loop sensitivity (offline cannot do feedback): replay saved observations with the hand position artificially shifted to see the controller's
   sign and saturation, then calibrate K; confirm in the simulator with <=10 episodes first.

## 6. Honest limits

- Exp5 had the exact game source, a 10x10 binary state, discrete actions, and no latency; Breakout's 517 (vs PPO 25) is partly the task being solvable
  by a landing-column formula. Seaquest and Asterix, which need more than geometry, only matched PPO (53 vs 55; 53 vs 89 best seed).
- Exp6 results scale with passes (54 -> 81-84 % vs the hidden nets) and with 90 turns of feedback; budget 0 was a 336-line design with 0 tests.
  Authors' rule set removed training/search/ran-the-net, so improvement came from analyzing play outcomes, which is simulator feedback.
- Exp4 had one failure fully visible in the prompt, a 3.5 % edit, no feedback, and still verified only by the harness; the physics were low-dimensional (position/velocity of 3 bodies).
- Exp8 Gemma: nothing localized, so no gain. Do not expect a constructive edit to help a model whose failure is diffuse.
- Not transferable: the tanh saturation trick (SwiGLU has no hard saturation; rely on ramp pairs and large gates, and the silu negative lobe leaks);
  logit margins against softmax sampling (SmolVLA outputs a flow velocity; the analogue is gain/clipping across 10 steps x 50 action tokens);
  state read from clean channels (SmolVLA has image + VLM features + proprio; hand pose and "holding" are readable, object/plate pose and
  velocity are not, RESULTS.md finding 3); RMSNorm rescales anything you write; bias-free units need a constant direction.
- Everything "from scratch" in the traces had prompt hints (full rules/source) and passes; assume you need ~10-50 offline+sim trials per circuit.
