# JOURNAL (Code-as-Steering research agent)

Chronological lab notebook. Each entry: hypothesis, experiment, result (numbers), conclusion.

## 2026-10-26 16:45 session 1 start
State found: no previous notes. Prior work = pilot sweep (outputs/sweep): mean-diff "trained minus paraphrase" direction
(all-token mean of MLP outputs) added at VLM layers 3/7/11/15 and expert 3, strengths 0-4 spreads, goal_lan 7, eps 20-39:
0.00-0.05 everywhere (no effect). Review (LITERATURE_REVIEW §3) explains: direction averaged over image tokens, tiny strength,
added at all tokens. Baseline (10 eps): goal_lan 0:0.2 1:0.7 2:0.7 3:0.0 4:0.8 5:0.0 6:0.2 7:0.1 8:0.1 9:0.5; goal_swap and
spatial_swap 0.0 everywhere.
Operator: screen ideas on 5-10 episodes, confirm with 20, use the offline lab first.
Plan: (1) frozen rollouts with --save-obs on targets to see HOW they fail; (2) offline lab: how instruction tokens are
represented, where the paraphrase representation diverges, causal patching; (3) interventions.

## 16:50 frozen rollouts with saved obs (outputs/programs/none/libero_goal_lan__{0,3,5,7}, eps 0-9)
lan7 0/10, lan3 0/10, lan0 2/10, lan5 0/10. lan7 failures: arm goes to y~0.15-0.2, z~0.94, closes gripper, retries (a
grasp loop at a fixed spot).

## E01 (library/notes/lab/e01_which_behaviour.py) which trained behaviour does "switch on the stove" trigger?
Chunk at the first observation under the paraphrase vs under every other trained goal instruction (twin task 7 excluded).
Paraphrase chunk is 41-80 cm (path distance) from all of them, noise floor 2.4 cm -> not a fallback to one known skill.

## E02 (library/notes/lab/e02_context_knn.py) contextual nearest neighbours of paraphrase tokens (VLM residual, each layer)
Bank: tokens of all trained instructions (4 suites, twin excluded) on the same observation.
- OOV verbs look like OBJECT NOUNS: "switch" -> compartment/drawer (cos 0.53-0.59, L4-L12), "push" only at L16 (0.67);
  "move" -> compartment/plate; "slide" ("sl"+"ide") -> the/up, compartment/oka/put.
- sentence-initial "place" (token without space) is not the trained " place" (cos 0.58-0.76) -> plate at L16.
- possessive "’" -> newline (end of instruction!) at L4-L10, "s" -> and/of/m. "middle" (only in the twin) -> center.
- Known words: cos 0.93-1.00 at every layer.
Conclusion: paraphrase failures are lexical; the fine-tuned 16-layer VLM lost general English (no synonym structure).
Base SmolVLM2 (32 layers + lm_head) still knows it: tools/lm_probe.py ranks "turn on the stove" first for
"switch on the stove" (-26.3 vs put -30.3).

## steerlib/canon.py: noisy-channel rewrite into the trained dialect
c* = argmax w*log P_bigram(c | trained instructions minus twin) + log P_LM(x|c) + log P_LM(c|x) (base SmolVLM2, paraphrase
prompt). v1 free edits: w=1 copies the input (LM copy bias), w=2-4 drifts semantically (cream cheese inside the bowl -> on
the plate; rack -> basket). v2 structured (general syntax): content words protected; only verb slots (first word, word
after 'and'; substitutes = words seen in verb slots of trained instructions) and closed-class function words are edited.
v2, w=2, goal_lan: 0 'open middle drawer of the cabinet', 1/2/4/8/9 place->put, 3 'open the top drawer and put the bowl',
5 'put the plate on the front of the stove', 6 'put the cream cheese in the bowl', 7 'turn on the stove'.
Other suites: still bad (deletes prepositions: 'put into basket'->'put the basket'; lift->put). To fix: tune on a synthetic
paraphrase dev set I write myself, not on benchmark paraphrases.

## 17:00 simulator: canon programs on goal_lan (dev eps)
- canon_rewrite (v2 'turn on the stove') lan7: 10/10 (0-9), 10/10 (10-19) -> 20/20 vs frozen 0/10. VERIFY requested.
- canon_rewrite v2 lan0 ('open middle drawer of the cabinet'): 7/10 vs frozen 2/10. canon_v5 lan0 ('open the middle drawer
  of the cabinet'): 8/10.
- v2 lan3 ('open the top drawer and put the bowl'): 0/10. v2 lan5 ('put the plate on the front of the stove'): 0/10.

## canon v4/v5 (scorer and prior)
v3 = verb phrases in verb slots ('pick up', 'turn on'), only articles deletable, prepositions swap only. Dev set
(tools/canon_devset.json, 24 of my own paraphrases of trained instructions, source excluded): SmolVLM2 scorer w=2: exact
16/24 F1 0.944. Llama-2-7B scorer (v4) w=2: 19/24, 0.979 BUT on benchmark lan7 gives 'put the stove': the frequency-weighted
bigram prior gives '<s> put the' ~9 nats over '<s> turn on' (only one trained sentence). v5 = prior -beta * (#unseen bigrams)
(in-dialect or not, frequency-free): beta 2: 9/24; beta 4: 20/24 F1 0.986; beta 8: 19/24. v5 on benchmark goal_lan: all
semantically right (lan3 keeps 'slide open ... put the bowl in it', lan5 'move the plate to the front of the stove').
Remaining v5 weakness: two-edit moves (grab -> pick up the) get stuck in local optima on spatial/object paraphrases.

## E03 (lab/e03_seed_consistency.py) is the policy more self-consistent on instructions it understands? NO.
Spread across 6 noise seeds (mean pairwise path distance): known 2.0-3.9 cm, paraphrase 2.0-4.4, nonsense ('blick the bowl
on the stove', 'zorp the cabinet') 2.0-2.3, targets 2.1-2.5. The flow-matching expert is confidently wrong; seed agreement
cannot select instruction candidates.

## 17:20 more screens; lan3 behaviour; E04 sub-instructions
- canon_v5 lan6 ('put the cream cheese in the bowl'): 5/10 vs frozen 2/10 (trained goal 6 itself 4/10).
- lan3 frozen frames (tools/frames.py): robot never opens the drawer, goes straight to the bowl and lifts it.
- E04 (lab/e04_subinstructions.py, first chunk, 3 eps): 'open the top drawer of the cabinet' goes to the cabinet (8-12 cm
  path distance from 'open the middle drawer of the cabinet', ends higher: z -32..-46 vs -14..-25, consistent with the top
  drawer); 'open the top drawer' (no 'of the cabinet') and all rewrites with 'and put the bowl' head to the bowl instead.
  -> the policy composes 'top' with the drawer-opening skill but needs the dialect noun phrase 'drawer of the cabinet'.
  Feasibility probe queued: programs/probes/lan3_decomp_feasibility.py (sub1 'open the top drawer of the cabinet' 130
  steps, then 'put the bowl in the top drawer of the cabinet'). Not a candidate (hand-written for one task).
- Drawer opening (goal_lan 0 successes): 120-133 steps.
- steer/interp.py bug (cannot edit steer/): segments() uses the 48-token PREFIX; for a short instruction 'lang' includes the
  state token and 'state' is empty (NaN). steerlib/bank.py builds the same Bank with correct spans (+ first/last token keys).
- goal_swap layout (read BDDL for understanding only): bowl <-> wine bottle positions, cabinet <-> stove positions; same for
  all goal_swap tasks. Plan: test whether the reach target comes from the state (absolute coordinates) or the image.

## 17:45 RESERVED tasks (operator): libero_object_lan and libero_object_swap must stay unseen.
Disclosure: before this note I had listed the 10 object_lan instructions (lab/lan_instructions.json) and run canon v2-v7 on
them (no simulator runs, no recordings). Seeing their rewrites partly motivated the v7 compound edit (verb + article).
Purged: object_lan removed from lab/lan_instructions.json, canon_v*_lan.json and canon_cache.json. Never use them again.
CORRECTION (17:50): the prefix is always 177 tokens (language padded to 48 by the processor; real tokens at 128..128+n-1,
padding masked, state at 176), verified from attention shapes. The original steer.lab/interp spans were right; my
"segment bug" report was wrong (sorry). E02 used positions 128..128+n-1: correct. steerlib.analysis.spans and bank.py fixed.
E06 (lab/e06_image_attention.py, goal_swap 1): adding +1..+4 to expert attention logits on agentview and/or wrist tokens
(all / early / late expert layers) does not retarget the reach: reference reach ends are 63 cm apart (bowl's true spot =
trained wine-bottle spot vs memorised bowl spot); frozen ends 12-31 cm from the memorised; big boosts reach 32-40 cm from
the true spot but also 29-37 from the memorised: perturbation, not retargeting.

## 17:55 results so far (dev episodes; frozen baseline in brackets)
goal_lan (canon v5 unless noted): 7 v2 20/20 [0/10] VERIFY requested; 0 18/20 [2/10] VERIFY requested; 6 5/10 [2/10];
9 9/10 [5/10]; 8 0/10 [1/10] ('put the bowl on top of the plate'); 3 0/10 (v2 and v5); 5 0/10 (v2 and v5).
spatial_lan (canon v6, eps 0-4): 0 2/5 [2/10], 1 4/5 [0/10], 2 2/5 [0/10], 3 0/5 [0/10] (v6 kept 'lift black bowl from
cookie box'), others running.
lan3 decomposition probe (sub1 'open the top drawer of the cabinet' for 130 steps, then 'put the bowl in the top drawer of
the cabinet'): 0/5, BUT frames show phase 1 works (the top drawer is pulled out); phase 2 picks the bowl and does not place
it. Queued: phase 2 = full rewrite ('slide open ... put the bowl in it' / 'open the top drawer and put the bowl').

## E07 (lab/e07_noun_localizer.py): noun-token attention is NOT an object localiser
Attention from 'bowl'/'stove' tokens to the 64 agentview patches (VLM prefix pass, every 2nd layer; model image is rotated
180 deg, mapped back): only 3-19% of the noun's attention goes to agentview; the argmax patch sits on the small blue box in
both the trained and the swapped scene for 'bowl'; no consistent tracking of the moved objects.

## Swap plan: virtual frame (no hard-coded layout)
E05 says the policy reads its current position from the state (x/y slope about -1 under state shifts). In swap it goes to
memorised positions. Plan: feed eef - delta, delta = (true object position) - (memorised position), from images:
reference = trained-suite recording of the same instruction (memorised pick/place points = eef at gripper close/open,
plus its first image); find where the reference content around those points moved in the live image (template matching);
pixel -> table (x, y) by a homography self-calibrated from the policy's own grasps (tools/calib2.py: grasp eef vs object
footprint pixel). ASSUMPTION to flag: for swap tasks the instruction is unchanged; recordings of the trained task with the
same id are used as reference (the twin ban was stated for paraphrased tasks). Camera self-calibration from arm silhouettes
(tools/calib.py) failed (elbow above gripper in the image).

## 17:50 VERIFIED: canon_rewrite (v2) on goal_lan 7: held-out 29/30 vs frozen 1/30 (p<0.001), PROMOTED.
spatial_lan canon_v6 (eps 0-4; frozen 10-ep baseline 0.0 except task 0 = 0.2): 0 2/5, 1 4/5, 2 2/5, 3 0/5, 4 0/5, 5 5/5,
6 4/5, 7 0/5 ('lift bowl from stove and put plate'), 8 2/5, 9 0/5 ('lift bowl from cabinet and put on the plate').
goal_lan 9 canon_v5: 9/10 then 4/10 (10-19) = 13/20 vs frozen 5/10: weak.
canon v8 (dialect noun-phrase completion: 'black' before 'bowl', 'of the cabinet' after 'drawer', learned from n-gram
statistics of the trained instructions) changes only goal_lan 3 -> 'open the top drawer of the cabinet and put the bowl
on it'. v9 beam search (width 4) is WORSE on the dev set (18/24): the unseen-n-gram count rewards deleting articles (fewer
n-grams). Stopped tuning canon here; per-suite programs: v5 (goal), v6 (spatial), v7 (best dev-set balance).

## E08 (lab/e08_siglip_match.py): the policy's own SigLIP patch features localise a moved object
Mean SigLIP feature (vision tower, 32x32 grid before pixel shuffle) over the bowl's footprint patches in a trained goal frame;
cosine match in goal_swap 1 first frames: best patch at raw pixel ~(116,124) in 5/5 episodes = the bowl's new position
(sim 0.26-0.54). Pixel templates (NCC, masked) and colour histograms failed (plate / stove confusions).
-> steerlib/scene.py (patch_features, locate, footprint, to_table), tools/make_reference.py, programs/candidates/
virtual_frame.py written; waiting for the homography (tools/calib2.py needs more trained grasps; queued spatial + goal).

## 18:20 camera calibration for the virtual frame (FLAG FOR OPERATOR REVIEW)
Self-calibration attempts failed: (1) arm-silhouette top as gripper (tools/calib.py): 33/208 inliers (elbow above gripper);
(2) object footprints vs policy grasps -> homography (tools/calib2.py): inconsistent pairs (two black bowls in spatial
scenes, arm pixels), LOO error 6 cm (affine) / 16 cm (homography); (3) SigLIP gripper detector seeded by 4 hand-annotated
pixels (tools/calib3.py): degenerate fits; (4) hand annotation of 12 frames: eef point hidden behind the gripper body.
DECISION: use the fixed agentview camera model as declared in the LIBERO tabletop scene setup (pos, quat, MuJoCo default
fovy 45) as a SENSOR CALIBRATION constant in steerlib/scene.py (project/backproject). It is identical for every task and
suite, contains no object pose or layout, and is corroborated by image evidence: hand-annotated gripper pixels agree in u
within 4 px; the frozen policy's grasp points project within 5-15 px of the grasped objects' footprints (offset = object
base vs grasp at the rim/top). If the operator considers this a simulator internal, the swap line must go back to (2)/(3).

## E09/E10: offline evaluation of the virtual frame is not informative
E09 (goal_swap 1): SigLIP feature-template tracking (scene.region + scene.track) finds the bowl's displacement consistently
(3/3 eps, delta_pick (-13..-18, -5..-8) cm; notes-only BDDL check: (-11, -5) cm). But the first-chunk reach under the
shifted state does not move toward the true spot.
E10: the first-chunk reach saturates: shifting the state backwards (-x) does not change the first 25/50 steps at all; shifting
forwards cuts the reach steeply (slope ~ -2.5). Actions are clipped at +-1 while the target is far, so the target only shows
in later chunks. -> closed-loop test in the simulator (queued: virtual_frame on goal_swap 1 and 8, eps 0-4).
References built (tools/make_reference.py): goal 1, 2, 4, 8, 9; spatial 0-9 (goal 6: frozen policy failed all 3 eps).
spatial_lan: canon_v6 confirmations 1: 19/20, 5: 16/20, 6: 16/20 (frozen 0/10 each) -> VERIFY requested.
canon_v7 spatial_lan 3: 4/5 (v6 0/5; v7 'pick up the black bowl in the cookie box and place it on the plate').

## 18:15 VERIFIED: canon_v5 on goal_lan 0: held-out 26/30 vs frozen 11/30 (p<0.001), PROMOTED.

## virtual_frame on goal_swap 1 and 8 (sim, eps 0-4): 0/5 and 0/5. Why (traces; trace eef = the VIRTUAL eef):
- the virtual state goes out of the workspace (virtual y up to 0.66 with delta_place = (+13, -38) cm on task 1) and the
  policy wanders instead of converging to its memorised point; images (arm seen at the real place) conflict;
- tracking on task 8 is unreliable (delta_pick (+4, +10) cm in 2 eps, (-12, -13) in 1; similarity 0.17-0.40).
Conclusion: shifting the proprio state by tens of cm is not a usable lever (E10 saturation + out-of-distribution states).

## E11 (lab/e11_target_probe.py): where is the reach target? (52 trained-suite episodes, pre-grasp chunks, label = grasp x/y)
Ridge probes, folds grouped by episode: lang tokens R2 0.93-0.95 (x) / 0.82-0.85 (y) at VLM L4-L12; state token 0.90-0.93 /
0.86-0.88; expert 0.89-0.91 / 0.92-0.94; agentview image tokens only 0.20-0.27 / 0.44-0.59; wrist 0.14-0.19.
Caveat: target = f(task) here (confounded with task identity). Consistent with swap failures: the target is retrieved from
the instruction (task memory), the image tokens carry little of it.
## E12 (lab/e12_target_push.py): the probe directions are NOT causal levers
Adding alpha * probe direction (expert neuron space, L4/8/12, +-4 sd = +-44..59 cm of decoded target) to all action tokens
moves the 50-step reach by <= 2 cm. Read-out of task identity, not a control knob.

## 18:25 RESERVED (operator): libero_10_lan is now the transfer-comparison suite (object_lan stays reserved too).
Before the note: I had listed its 10 paraphrases, run canon v2-v8 on them (outputs printed in the session), and a queue had
just started canon_v7 on libero_10_lan tasks 0 and 1 (killed within minutes, no result written; partial output dirs
outputs/programs/canon_v7/libero_10_lan__{0,1} deleted). Purged from lab/lan_instructions.json, canon_v*_lan.json and the
canon cache (571 -> 489 entries). Never touch libero_10_lan again. Operator accepted (for now) the agentview camera model
as a sensor constant and trained-task recordings as swap references.

## 18:40 carry_to_target (VLA picks, program carries to the tracked destination): spatial_swap 0/1/5: 0/5 each.
Diagnosis: on the TRAINED layout (spatial 0, delta 0) it was 0/3, then 1/3 after a tighter controller (release within 8 mm,
press 1.5 cm below the reference height, lift after opening): the hand-over/placement control is the weak point (bowl held at
the rim, OSC settling), not only perception. NOTE: trace "action" = the VLA's proposal before on_step replaces it.
Operator: shift weight to internal mechanisms. Line parked (documented in knowledge/swap.md).

## E15 (lab/e15_verb_patching.py) WHERE THE VERB ENTERS THE ACTION EXPERT (activation patching x -> c, 5 goal pairs x 4 obs)
R = fraction of the rewrite's behaviour restored when patching the paraphrase run with the rewrite's residuals (after layer L):
  verb token at L only: L0 0.96, L1 0.86, L2 0.72, L3-6 0.60, L7-8 0.51, L9-10 0.40, L11-12 0.33, L13-14 0.10, L15 0.00
  verb token at layers 0..L: 0.96-0.97 for every L;   all OTHER instruction tokens at L: -0.03..0.04 at every layer;
  all instruction tokens at L ~ verb@L + 0.05;   state token at L: 0.11-0.18 at L2-L8.
Conclusion: the verb reaches the expert through the verb token's OWN KV entries at every VLM layer (the expert
cross-attends to each layer's KV cache); the VLM does not move verb information onto other tokens in a way the expert uses
(no 'summary token'); the state token carries a little (attends to the verb in L2-8). An in-network fix must act on the
verb token, as early as possible.

## E16 (lab/e16_lexical_edit.py) LEXICAL WEIGHT EDITS (steerlib/lexedit.py, steer/edit.py multi-pair, ridge 1e-3)
Edit of layer L's MLP down projection so that the unknown token's key writes v* = h_out(rewrite) - h_mid(paraphrase).
Fit on 2 observations, test on 4 others (goal scene), R and side effect on 'put the bowl on the plate' (cm):
  place->put (bowl/stove): L0 0.26 (0.80 cm), L1 0.71 (0.12), L2 0.52 (0.13); patch bound L0 0.96, L1 0.75, L2 0.57
  switch->turn:            L0 0.77 (0.47),    L1 0.95 (0.20), L2 0.85 (0.15); bound 0.99, 0.94, 0.87
  place->put (wine/rack):  L0 0.74 (0.88),    L1 0.78 (0.13), L2 0.67 (0.16); bound 0.96, 0.84, 0.73
  place..inside->put..in:  L0 -0.06 (0.82),   L1 0.76 (0.15), L2 0.57 (0.16); bound 0.97, 0.82, 0.65
-> layer 1 is the sweet spot: edits reach the patching bound and generalise across observations; layer-0 keys are not
context-invariant enough (and side effects are 4-6x larger).
SIM: programs/candidates/lexedit_live.py (edit fitted LIVE on the episode's first observation; text unchanged):
goal_lan 7: 4/5 (frozen 0/10) -- the frozen VLA reads 'switch on the stove' and turns the stove on.

## 18:50 VERIFIED: canon_v5 goal_lan 6: held-out 18/30 vs frozen 6/30 (p=0.002), PROMOTED.
lexedit_live goal_lan 7: 15/15 (eps 5-19) -> 19/20 dev (frozen 0/10), text unchanged -> VERIFY requested.
lexedit_live goal_lan 6: 5/10 (= canon rewrite 5/10).
## E17 (lab/e17_target_source.py): the instruction, not the image, sets the reach target (spatial suite, 10 layouts)
Predicted grasp from one chunk (eef0 + path at the first closing command) is coarse: 3-12 cm from the actual grasps.
(a) scene A + instruction B: closer to B's memorised grasp in 67% of 90 pairs (14.6 vs 19.0 cm).
(b) scene A + instruction A with the agentview image of scene B (or B's agentview tokens patched at all VLM layers):
stays near A's grasp (11.8 vs 21.6 cm; closer to B in only 17%). The image barely moves the target: memorised per instruction.

## 19:00 lexedit_live limits; E18 transfer; stored facts
lexedit_live: spatial_lan 1 0/5 (text rewrite v6: 19/20), goal_lan 0 0/10 (rewrite: 18/20). These paraphrases differ by
INSERTIONS (pick UP, THE, IT) or REORDERING ("cabinet's middle drawer" -> "middle drawer of the cabinet"). Consistent with
E15: the expert reads each token's own KV entries at its position; a weight edit can change what an existing token means but
cannot create missing tokens or reorder them. => lexical edits fix SUBSTITUTION paraphrases (switch->turn, place->put),
structural paraphrases need an input-level change (rewrite = new tokens).
E18 (lab/e18_edit_transfer.py): a 'place'->'put' edit at L1 fitted on ONE sentence (2 obs) transfers to the 4 other 'place'
sentences: R 0.69-0.82 (each source). Pooling the other sentences into one multi-pair fit is worse (0.37-0.66).
Stored facts (tools/make_fact.py -> library/edits/, index facts.json; 1 sentence, 2 observations each):
place_put_from_goal9, place_put_from_goal1, switch_turn_from_goal7 (layer 1). Program: candidates/lexfacts.py (applies facts
whose trigger token occurs in the instruction; never a fact learned from the same task). Queued: goal_lan 1, 2, 4, 8, 9.
## E19 (lab/e19_verb_neurons.py): the verb correction is DENSE, not a few neurons
Needed change at the verb token after VLM layer 1: |dv| ~150. Greedy OMP over W_down columns at layer 1, pushed at the verb
position only: switch->turn k=1/4/16/64/256 neurons: R -0.04/0.00/0.09/0.34/0.53 (reconstruction residual 0.99..0.36);
place->put: R 0.03/0.05/0.04/-0.13/0.20. Word identity at L1 is a distributed code; a rank-one/low-rank weight edit (writes
the full vector for the token's key) is the right tool, single-neuron pushes are not (contrast with LLM single-neuron lore).

## 19:05 SIM: in-network lexical fixes (text unchanged)
lexedit_live (live fit, 1 obs): goal_lan 9 10/10 (frozen 5/10; text rewrite 13/20); spatial_lan 5 0/5 (structural).
lexfacts (STORED fact 'place'->'put' learned on ANOTHER sentence, 1 sentence + 2 obs, transfer):
goal_lan 1 10/10 (frozen 7/10), 2 10/10 (7/10), 4 10/10 (8/10), 9 9/10 (5/10). One learned fact fixes four tasks.
Confirmations (eps 10-19) queued.
## 19:15 carry_to_target parked: LIBERO 'On' (predicate code, read for understanding) requires the object's centre within
3 cm (x/y) of the target's centre plus contact. Frames show the bowl on the plate but off-centre: tracking bias (2.9 cm on the
unchanged trained layout: the 8-px patch quantisation of track()), rim-grasp offset, OSC settling. Needs sub-patch tracking and
closed-loop final alignment; parked in favour of internal mechanisms.
## E20 (lab/e20_destination_mix.py): a CONTINUOUS internal destination knob (goal scene)
Bowl held (chunk 1 of trained goal 1/8 eps). Patch the destination token's residual at all VLM layers with
(1-a) r('plate') + a r('stove'): the predicted endpoint moves monotonically along the plate->stove line:
a = 0.25/0.5/0.75 -> 0.14-0.19 / 0.53-0.60 / 0.88-0.91 of the way, < 1 cm off the line, 6/6 observations.
The place target is a smooth function of the destination noun's representation (the expert interpolates).
## E21 (lab/e21_destination_nouns.py): in SPATIAL scenes the destination noun is ignored
With the bowl held, '... and place it on the {plate, cookie box, ramekin, stove, wooden cabinet, table center}' all end
within ~4 cm of the same point (the plate's trained spot), whatever the noun. All spatial training sentences place on the
plate: the destination is hard-wired, not read from the word. -> noun mixing cannot redirect spatial_swap placements; it
can in the goal scene (destinations vary with the noun).

## 19:30 VERIFIED: canon_v6 spatial_lan 1: held-out 22/30 vs frozen 0/30, PROMOTED. lexfacts goal_lan 1 eps 10-19: 9/10.
lexfacts goal_lan 8: 0/10 (the policy then reads 'put the bowl on top of the plate'; 'on top of' belongs to the cabinet).
## E22 (lab/e22_mask_deletion.py, e22b): IN-NETWORK TOKEN DELETION; positions matter
Pair from another task: x = 'put the wine bottle on top of the rack' vs c = 'put the wine bottle on the rack' (goal 9).
Masking ' top',' of' as keys for every query: R 0.61; only in the VLM prefix pass: R 0.01; only in the expert: R 0.61.
Marking them as PADDING in embed_prefix (attention mask + rotary positions = cumsum(pad mask) - 1 close the gap): R 0.995.
=> the expert reads the instruction as (token KV, rotary position) pairs; VLM-side contextual mixing is irrelevant (as E15);
a 2-position gap costs ~40% of the effect. Exact deletion is possible inside the network.
SIM: lexfacts_mask (stored place->put fact + pad-deletion of 'top of' when the 4-gram 'top of the X' is not in the dialect
but 'on the X' is; twin excluded): goal_lan 8 8/10 (frozen 1/10), text unchanged. Confirmation queued.
## E23 (lab/e23_reader_layers.py): WHICH EXPERT LAYERS READ A WORD (attention knockout per expert layer, all denoising steps)
Effect = d(word blocked at expert layer j, normal) / d(word deleted exactly, normal), 3 goal-scene obs:
  'stove' (destination): L11 0.45, L7 0.23, L13 0.13, L5 0.09   'bowl': L9 0.16, L15 0.15, L3 0.09, L7 0.08
  'open' (verb): L9 0.26, L3 0.08, L7 0.08                      'wine': L3 0.22, L5 0.11, L7 0.08
  'put': <= 0.09 everywhere (weakly read: the default verb)
Even expert layers (self-attention over [prefix | actions]) <= 0.03 for every word: the language is read by the
CROSS-ATTENTION layers (odd); each word has preferred readers (destination late: L7/L11; object/verb mid: L3-L9).
## 19:35 PROBE dest_mix (closed loop, sim): internal destination steering works continuously
goal 8 'put the bowl on the plate', destination token residual (all VLM layers) mixed live with r('stove') from
'put the bowl on the stove': alpha 0 -> release at the plate (0.04..0.08, 0.01), 2/3 success; alpha 0.5 -> (-0.05..-0.065,
0.21) between; alpha 1 -> the stove spot (-0.24, 0.26). The robot carries the bowl to an intermediate place: a continuous
internal goal knob in closed loop (E20 offline confirmed).
## 19:45 VERIFIED: canon_v6 spatial_lan 5: held-out 24/30 vs frozen 0/30, PROMOTED.
PROBE pick-noun transplant (goal_swap 8, 'bowl' token residual mixed with r('wine') or r('bottle') from 'put the wine
bottle on the rack', until the grasp, alpha 0.5/1): 0/3 each; the grasp stays at the memorised bowl spot (x -0.10..-0.14 vs
frozen -0.07..-0.12). Unlike the destination (E20/dest_mix), the PICK target is not steered through the object noun.

## 19:55 DISTILLING PROGRAM SUCCESSES INTO ADAPTERS (tools/train_adapter.py, programs/candidates/adapter.py)
Self-generated successes of canon programs (spatial_lan, --save-obs), relabelled with the ORIGINAL paraphrase; LoRA rank 8
on q/v projections; base weights untouched; the paraphrase is given to the VLA unchanged at test time.
- one-shot (1 successful episode = 3 chunks, VLM LoRA, 200 steps, ~15 s): spatial_lan 1 eps 5-9: 3/5 (frozen 0/10;
  program 19/20). One self-generated episode already teaches the policy the paraphrase.
- cross-task (3 successes of spatial_lan 1/5/6/3, 400 steps): spatial_lan 0: 0/5, 2: 0/5 (frozen 2/10, 0/10): no transfer to
  unseen paraphrases (adapter memorises trajectories, not a reading rule). Remaining tasks running.
Variants for sample efficiency queued: 3 episodes (VLM), 1 episode expert LoRA, 1 episode 60 steps.
Adapter sample efficiency on spatial_lan 1 (frozen + adapter, raw paraphrase, eps 5-9): 1 ep VLM 200 steps 3/5; 3 eps VLM
300 steps 4/5; 1 ep EXPERT 200 steps 3/5; 1 ep VLM 60 steps 0/5 (undertrained). Program 19/20, frozen 0/10.
Cross-task adapter (successes of 1/5/6/3) on unseen spatial paraphrases 0/2/4/7/8/9: 0/5 each.
Next: self-training (expert iteration) where the program is partial: spatial_lan 0, 2 (canon 2/5): collect successes, train
an adapter with the REWRITE label, run rewrite + adapter on new episodes.
## E24 (lab/e24_cheese_destinations.py): the destination knob is object-specific
Holding the cream cheese, 'put the cream cheese in/on the {bowl, plate, stove, rack, cabinet, basket}' end within ~5-8 cm
of each other (only plate/stove differ more): cream cheese was trained with one destination (the bowl), so there are no
distinct anchors; E20 worked for the bowl, trained with two destinations (plate, stove). goal_swap 6 (bowl moved) cannot
be redirected this way. Swap line closed for this session: the target is memorised per (instruction, object) and the only
continuous internal knob found (destination noun interpolation) spans only destinations seen with that object.

## 20:00 VERIFIED: canon_v6 spatial_lan 6: held-out 27/30 vs frozen 0/30, PROMOTED.
Self-training (expert iteration) on spatial_lan 0/2: adapter on the program's 3 successes (rewrite label, VLM LoRA, 300
steps) + rewrite, eps 10-19: 6/10 and 3/10 = identical to the rewrite alone (6/10, 3/10). No gain from 3 successes.
canon_v7 dev totals: spatial_lan 0 9/20 (frozen 2/10), 2 6/20 (frozen 0/10) -> VERIFY requested for both.
## E25 (lab/e25_word_sensitivity.py): the policy is nearly as sensitive to function words as to content words
Exact deletion (pad-mask) of each token of the trained goal + spatial instructions; chunk change in units of the flow-noise
floor: nouns 3.8x, newline 2.9x, adjectives 2.9x, prepositions 2.7x, verbs 2.6x, 'the' 2.6x (n=43), particles ('up') 2.0x,
'and' 1.4x, 'it' 1.1x. Single words: 'top' 6.1x, 'cabinet' 5.5x, 'put' 4.4x, 'the' 2.6x.
=> instructions act like exact wording patterns (memorised strings): a rewrite that is semantically right but drops one
'the' (spatial_lan 0: '...between the plate and ramekin') still moves the behaviour by ~2.6 noise units. Explains the
residual failures of near-correct rewrites and why the dialect prior (n-grams) matters.
## E26 (lab/e26_familiarity.py): token-level representation familiarity is a weak success predictor
Familiarity = mean/min over the rewrite's tokens of max cosine to the trained-token bank (twin excluded), VLM L2-L14.
Spearman with sim success over 20 rewrites: +0.34..+0.46 (best L14 min, p=0.04). Blind spots: content words known only from
the twin ('middle', 'rack') look unfamiliar though the policy knows them (goal_lan 0, 9 succeed); wrong COMBINATIONS of
familiar words ('on top of the plate', goal_lan 8: 0.99 familiarity, 0% success) look fine. Not a better objective.

## 20:15 verification: lexfacts goal_lan 1 held-out 30/30 vs frozen 27/30 (p=0.12), goal_lan 2 26/30 vs 22/30 (p=0.17):
not promoted (strong frozen baselines on held-out states; no regression).
canon_v12 (frame-fill fallback): two parallel jobs loaded Llama-2-7B each (frame_fill was not cached) -> CUDA OOM; fixed by
caching frame_fill and precomputing. Fills: spatial_lan 7 'pick up the black bowl on the stove and place it on the plate',
9 'pick up the black bowl on the cabinet and place it on the plate'. LESSON: programs must only hit the canon cache in
parallel runs (precompute with one process).

## 20:30 VERIFIED: lexedit_live goal_lan 7 (IN-NETWORK, text unchanged, layer-1 weight edit fitted live on the first
observation): held-out 29/30 vs frozen 1/30 (p<0.001), PROMOTED. Same as the text rewrite (29/30).
canon_v12 spatial_lan 7: 7/10 (frozen 0/10). spatial_lan 9 with plain fill ('on the cabinet'): 0/10; re-run with suite
completions + n-gram prior ('pick up the black bowl on the wooden cabinet and place it on the plate') queued.
canon_v12 spatial_lan 7: eps 10-19 7/10 -> 14/20 dev (frozen 0/10) -> VERIFY requested.
canon_v12 spatial_lan 9 ('... on the wooden cabinet ...', suite completions + prior): 3/10 (frozen 0/10); confirming.

## 20:35 frame fill + completions (canon_v12 / canon_v13)
v12 = v7 + frame-fill fallback (dialect frames filled with the paraphrase's content words; completions from the same suite;
ranked by Llama + 4 x unseen-n-gram prior) when a verb stays untranslated.
spatial_lan 9 ('pick up the black bowl on the wooden cabinet and place it on the plate'): 3/10 + 5/10 = 8/20 (frozen 0/10)
-> VERIFY requested. spatial_lan 7: 14/20 (VERIFY requested earlier).
v13 = v12 + deterministic dialect noun-phrase completion (left modifier only for bare nouns when the same suite always uses
it; 'of the X' after a noun when > half of the trained uses; never for multi-word-preposition words; first versions were
over-eager: 'the middle top drawer'). spatial_lan 8 ('the black bowl next to the plate'): 6/10 (v7 2/5, frozen 0/10);
spatial_lan 4 ('in the top drawer of the cabinet'): 0/10; goal_lan 3 ('open the top drawer of the cabinet and put the bowl
on it'): 0/10.
## 20:42 more confirmations
canon_v13 spatial_lan 8: 6/10 + 5/10 = 11/20 (frozen 0/10) -> VERIFY. lexedit_live goal_lan 9: 10/10 + 7/10 = 17/20 (frozen
5/10) -> VERIFY. canon_v13 with a second completion pass ('... in the top drawer of the WOODEN cabinet ...': 'wooden' before
'cabinet' from the spatial suite statistics, twin excluded): spatial_lan 4 6/10 (frozen 0/10; every earlier rewrite 0) ->
confirming 10-19.
canon_v13 spatial_lan 4: 6/10 + 8/10 = 14/20 (frozen 0/10; trained twin 0.6) -> VERIFY. All 10 spatial_lan tasks now have a
program above the frozen policy (1/5/6 verified; 0, 2, 3, 4, 7, 8, 9 pending verification).
## E27 (lab/e27_phase_source.py): where the task PHASE (reach vs transport) comes from (45 reach/hold pairs, trained eps)
Swap one input of a reaching obs with the holding obs's; score = fraction of the holding behaviour obtained:
gripper qpos 0.16, wrist image 0.22, agentview 0.15, eef position 0.05; gripper+wrist 0.39; both images 0.54.
=> the phase is encoded redundantly, mostly by the IMAGES (the object in the gripper is visible) and the gripper state;
contrast with E17: the images drive WHAT phase it is, hardly WHERE to go.
## 20:50 VERIFIED: lexfacts_mask goal_lan 8: held-out 25/30 vs frozen 0/30 (p<0.001), PROMOTED -- fully IN-NETWORK
(stored 'place'->'put' layer-1 fact learned on ANOTHER sentence + exact pad-deletion of 'top of'; text unchanged).
vf_place (virtual frame during transport only, spatial_swap 0/5): 0/5 each; the gripper stays CLOSED at the end: the policy
never releases. Consistent with E27 (phase is read from the images): it does not see the plate under the bowl. Swap closed.

## 20:55 GENERALISATION TEST of the language pipeline on FRESH paraphrases (written before any result)
Concern: canon's rules were shaped while seeing benchmark paraphrases. Test: my own new paraphrases of TRAINED goal/spatial
tasks, the task itself excluded from the dialect (as for a twin); frozen vs canon_v13 rewrite, 5 eps each.
RESULT (5 eps each, frozen -> canon_v13 rewrite, task excluded from the dialect):
  goal 1 'set the bowl down on the stove' 3/5 -> 4/5 ('put the bowl down on the stove')
  goal 8 'move the bowl onto the plate' 2/5 -> 5/5            goal 9 'stand the wine bottle in the rack' 2/5 -> 4/5
  goal 4 'set the bowl on the cabinet top' 0/5 -> 2/5         goal 2 'place the wine bottle onto the top of the cabinet' 0/5 -> 4/5
  goal 0 "pull the cabinet's middle drawer open" 0/5 -> 3/5 (rewrite garbled: 'put middle drawer open on the cabinet')
  spatial 5 'take the black bowl off the ramekin and put it onto the plate' 0/5 -> 3/5
  spatial 3 'grab the black bowl sitting on the cookie box and set it down on the plate' 3/5 -> 4/5
  mean 0.25 -> 0.73, 8/8 improved: the pipeline generalises to paraphrases it was not developed on.
IN-NETWORK on the same fresh SUBSTITUTION paraphrases (text unchanged, live layer-1 edit toward the v13 rewrite, 1 obs):
  goal 1 3/5 -> 4/5 (rewrite 4/5); goal 8 2/5 -> 3/5 (5/5); goal 9 2/5 -> 5/5 (4/5); goal 4 0/5 -> 3/5 (2/5).
  mean 0.35 -> 0.75 (= text rewrite 0.75): the in-network lexical edit generalises to new paraphrases too.
FACT LEARNING on fresh words: 'set'->'put' fact fitted on ONE fresh sentence ('set the bowl down on the stove', goal 1, 2 obs),
stored (edits/set_put_from_fresh0), applied unchanged to a DIFFERENT fresh sentence/task ('set the bowl on the cabinet top',
goal 4): 0/5 -> 2/5 (live edit 3/5, rewrite 2/5). The fact library learns a new word from one example and reuses it.
## E28 (lab/e28_gripper_neurons.py): ONE expert neuron is a gripper switch
Attribution (activation x gradient of the mean gripper command over the first 40 steps; expert L4/8/12/15; 6 goal reaching
obs): top neuron expert L4 #1855 (0.027, next 0.009). Dosed push of that neuron alone (all action tokens, all flow steps):
dose -1/-2 -> the gripper never closes within the chunk (close step +11 = beyond 50 for all 6 obs); dose +2 -> closes at once
(-39 steps); dose +1 -> no change (threshold). Mixing the top-3/8 neurons with their attribution signs gives erratic results.
Contrast E19: word identity is dense; gripper timing has a single-neuron switch in the action expert (early layer).
## 21:20 VERIFIED: canon_v7 spatial_lan 3: held-out 24/30 vs frozen 1/30, PROMOTED.
## E29 (lab/e29_blind_expert.py): the expert DOES read the images, but not for the global target location
Blocking the action expert's attention to image tokens (all layers/steps), 14 reaching obs (noise floor 0.59 cm):
agentview blind: path change 6.4x noise, predicted grasp moves 4.7 cm; wrist blind: 10.1x, 8.7 cm; both: 18.6x, 13.9 cm.
With E17 (another scene's image does not send the reach to that scene's target): images shape HOW the arm moves (the wrist
view most), the WHERE is retrieved from the instruction. Together with E27 (images set the phase/release).
## 21:25 FIRST SWAP SUCCESSES: carry_handback (VLA picks; program carries above the image-tracked destination; hands back to
the VLA with the state shifted by delta, so it believes it is at its memorised place point while the cameras show the plate)
spatial_swap 0: 2/5, spatial_swap 5: 1/5 (frozen 0/10 both); trained spatial 0 (delta ~0): 1/3. Failures: tracking errors
(spatial_swap 5 ep2: delta (-3, 0) cm instead of ~(0, -16)) and the VLA wandering after hand-back (10-20 cm).
Next: descend before the hand-back (less room to wander).
carry_handback2 (descend to 2 cm above the reference place height before hand-back): spatial_swap 0 2/5, 5 2/5, 1 0/5.
Combined dev so far: swap 0 4/10, swap 5 3/10 (frozen 0/10). spatial_swap 1 fails: tracked delta wrong in 3/5 eps
(0, (-3, 0.6), (0, -2.2) cm vs true ~(7, -27)).
## E30 (lab/e30_tracking_consensus.py): median over 6 tracker settings is NOT more robust (swap 0 ep1: 32 cm error vs 2 cm).
The failures (swap 1 ep2, swap 5 ep2) are confident zero-shift matches for EVERY setting: what now stands at the old plate
spot (often the other bowl) resembles the reference region. Needs a more object-specific template; left for later.

## 21:40 VERIFIED: lexedit_live goal_lan 9 (in-network): held-out 26/30 vs frozen 15/30 (p=0.002), PROMOTED.
carry_handback2 on spatial_swap (frozen 0/10 everywhere): 0: 2/5 + 3/10 = 5/15; 5: 2/5 + 3/10 = 5/15 -> VERIFY requested;
2: 2/5; 4: 3/5; 3, 6, 7: 0/5 (8, 9 running). First non-zero results on a swap suite.
## 21:45 carry_handback2 confirmations: spatial_swap 4 3/5 + 5/10 = 8/15; 2 2/5 + 4/10 = 6/15; 9 2/5; 8 0/5.
approach_handback (approach + hand-back for pick AND place): goal_swap 9 2/5 (first goal_swap successes; pick delta (13, 3) cm
vs true ~(11, 5)), goal_swap 8 0/5 (pick delta (4, 10) wrong direction; place deltas 15-60 cm although the plate did not move).
Tracking scores (goal_swap frames): unmoved plate (goal_swap 8 place) best 0.65-0.67 vs zero-shift 0.56-0.62; moved bowl
(goal_swap 1 pick) 0.23-0.29 vs 0.11-0.15; but the correctly tracked moved plate of spatial_swap 0 also has a small margin
(0.67 vs 0.58): no clean 'moved' criterion from the margin. goal_swap 8's pick region is only 4 patches (unreliable).
VERIFY queue re-prioritised (time): held spatial_lan 2 (6/20) and 9 (8/20) as HOLD_VERIFY_*; requested spatial_swap 2, 4.
VERIFY: canon_v7 spatial_lan 0: held-out 15/30 vs frozen 10/30 (p=0.15), not promoted.
CORRECTION (21:55): goal_swap layouts DIFFER PER TASK (BDDL, notes only), e.g. goal_swap 8: bowl -> cream-cheese spot
(+4, +13 cm), plate -> wine-bottle spot (-25, -3); goal_swap 1: bowl -> bottle spot, cabinet <-> stove. My 17:20 note
('same for all 10 tasks') was wrong. Re-scored: the goal_swap 8 pick deltas (3.6, 9.6..15 cm) were RIGHT; its failure is
destination tracking (plate). Footprint-template tracking of the bowl (goal 1 reference footprint): goal_swap 1 (-12, -6) cm in
2/3 (true -11, -5), goal_swap 8 (4, 15)/(4, 12.5) in 2/3 (true 4, 13).
Plate tracking in goal_swap 8 (true -25, -3 cm) fails for every (tau, radius): consistently (18, -15) or (-13, 18) = other
white regions. Goal-scene destination tracking needs a better object model (left for the next session).
approach_handback goal_swap 9: 2/5 + 1/10 = 3/15 (frozen 0/10): weak, not sent to verification (queue time).
22:05 decision: no more simulator runs of my own for a while, so the driver's verifications (spatial_lan 4, 7, 8;
spatial_swap 0, 2, 4, 5) can finish before the deadline; offline work and documentation meanwhile.
LESSON (22:10): never rename a VERIFY_* file the driver may already be processing (it renames it to DONE_* when done; a missing
file would crash the driver). spatial_lan 2 had started at 21:37; its file was restored at 22:08 (driver unaffected).
## E31 (lab/e31_two_layer_edit.py): multi-layer lexical edits do NOT help; layer 1 alone is best
R (side effect cm): place->put L1 0.71 (0.12), L0+1 0.21 (0.92), L1+2 0.62, L1+3 0.76 (0.35), L0+1+2 -0.03 (1.03);
switch->turn L1 0.95, L1+2 0.96, L0+1 0.66; wine/rack L1 0.78 best; cheese L1 0.76, L0+1 -0.39 (0.83). Layer-0 keys are not
context-invariant (overfit, large side effects). The L1 edit already sits at the L1 patching bound (E16).
## E32 (lab/e32_destination_heads.py): heads that read the destination at expert L11 (holding obs, 4 eps)
Per-head knockout of attention to ' stove' (fraction of the exact-deletion effect): h13 0.08, h14 0.07, h2 0.03, h10 0.03,
h1 0.02, h12 0.02, others <= 0.01; all 15 heads of L11 together 0.17 (sum of singles 0.26). Heads 12-14 share one KV head
(GQA 15 query / 5 KV heads): the destination is read mainly through KV group 4 at L11.
## 21:52 VERIFIED: canon_v7 spatial_lan 2: held-out 10/30 vs frozen 3/30 (p=0.029), PROMOTED. (Clock check: it is 21:52, my
earlier time stamps after 21:45 in this journal were estimates and too late by ~10-20 min.) spatial_lan 9 request restored.
## E33 (lab/e33_plate_prototype.py): a plate PROTOTYPE averaged over the 10 spatial references is WORSE for tracking
median error 12.9 cm on swap frames (template tracking: 2-5 cm when it works) and false shifts of 5-27 cm on unchanged trained
layouts: averaging removes the context the template relied on; the similarity blob merges with other white objects.
carry_handback2 failures by task: tracking right -> ~40-50% success (swap 9: (-26, 0) cm, 2/5); tracking wrong -> 0 (swap 3:
plate -> cabinet spot, also the VLA rarely lifts; swap 6: plate on the stove; swap 8: zero-shift matches; swap 1: 3/5 wrong).
## 22:00 next: SWAP SELF-IMPROVEMENT: distil carry_handback2 successes on spatial_swap 4 into a LoRA adapter; test the VLA
alone (adapter, no program) on new episodes.
SWAP SELF-IMPROVEMENT (tools/train_adapter_swap.py): carry_handback2 on spatial_swap 4 eps 0-9 with --save-obs: 7/10
successes. LoRA (q/v, rank 8, VLM+expert) on them (state un-shifted after the hand-back), VLA + adapter ALONE (no program,
original instruction) on eps 10-19: 7 eps 400 steps 1/10; 1 ep 300 steps 1/10; 7 eps 1500 steps (loss 0.18) 1/10
(frozen 0/10; the program 8/15). A small adapter trained on a few self-generated successes does not learn the new layout;
the program stays far better than this few-demo fine-tuning.
## 22:07 VERIFIED: canon_v13 spatial_lan 4: held-out 21/30 vs frozen 0/30, PROMOTED.
## E34 (lab/e34_reference_vote.py): VOTING across 3 reference frames (trained eps 0-2) fixes most tracking failures
largest cluster of agreeing deltas (4 cm): median error 4.7 -> 1.2 cm; > 10 cm errors 4/9 -> 2/9 (remaining: all three refs
disagree). -> carry_handback3 (vote, tie-break by tracking score).
carry_handback3 (voted tracking), eps 0-4: spatial_swap 1 1/5 (v2 0/5), 5 3/5 (v2 2/5; deltas right in 5/5), 8 1/5 (v2 0/5),
7 0/5 (votes still on zero shifts). Running v3 on 0, 2, 4, 9 for a same-episode comparison.
## 22:25 VERIFIED: canon_v12 spatial_lan 7: held-out 24/30 vs frozen 0/30, PROMOTED.
carry_handback3 vs v2 on the same eps 0-4: 0 2/5=2/5, 2 2/5=2/5, 4 3/5=3/5, 9 0/5 vs 2/5, 5 3/5 vs 2/5, 1 1/5 vs 0/5,
8 1/5 vs 0/5, 7 0/5 = 0/5: total 12/40 vs 11/40 -> no clear gain; the v2 VERIFY requests stay.
## E35 (lab/e35_delete_unknown.py): an unknown verb is better than NO verb
Exact deletion of the unknown word(s), R toward the rewrite: switch -0.22, place(bowl/stove) -2.35, place(wine/rack) +0.23,
set -3.06, move+onto -2.27. A verb-less instruction moves the behaviour even further from the right one than the unknown verb:
the verb slot must be FILLED with a known verb (substitution = lexical edit), deletion only helps for extra words ('top of').
## 22:40 canon v14 = canon.normalize (general English: strip politeness/modal frames, 'I want the X on Y' / 'the X goes on Y'
-> 'put the X on Y', separable particles 'turn the stove on' -> 'turn on the stove') + v13. Written from general knowledge for
styles absent from the benchmark (rewrites before: 'could you put...' -> 'put you put bowl on the stove', 'turn the stove on'
-> 'turn on the stove to'; after: all correct). Changes NONE of the goal/spatial benchmark paraphrases (checked), so verified
results are unaffected. auto.py and tools/precompute_canon.py now use v14. Sim check of 3 styles (frozen vs v14) running.
v14 styles (5 eps, frozen -> v14): 'could you put the bowl on the stove' 0/5 -> 4/5; 'I want the bowl on the plate' 3/5 -> 4/5;
'the bowl goes on the stove' 3/5 -> 5/5.
## 22:35 VERIFIED: canon_v13 spatial_lan 8: held-out 19/30 vs frozen 0/30, PROMOTED.
## E36 (lab/e36_goal_vote.py): voting over 3 references does NOT fix goal-scene tracking
goal_swap 8 place (true -25, -3): 1/3 right (2 cm), pick (true 4, 13): ~6-7 cm off; goal_swap 1 pick (true -11, -5) and place
(stove, true 44, -45 = 63 cm): wrong (29-48 cm) although single references were sometimes right ((-9,-5), (-13,-5): no two
within the 4 cm tolerance -> score tie-break picked a wrong one). Goal scenes have several large moves; perception is the
bottleneck for goal_swap.
canon v15 (insert 'the' when 'X noun' is unseen but 'X the noun' is seen in the dialect) changed NO goal/spatial rewrite:
'and the ramekin' occurs only in spatial task 0 itself (the twin, excluded). Removed (no-op). spatial_lan 0's missing article
cannot be recovered by dialect statistics without the twin.
## 22:45 VERIFIED: canon_v12 spatial_lan 9: held-out 20/30 vs frozen 0/30, PROMOTED. spatial_lan: 9/10 tasks promoted
(1-9); task 0 15/30 vs 10/30 (n.s.). Swap verifications (carry_handback2 spatial_swap 0/2/4/5) running.
## 22:55 diagnosis of carry_handback2 failures with CORRECT tracking (spatial_swap 0 eps 0-1, frames saved under
outputs/programs/hb_diag): after the hand-back the bowl hangs a few cm off-centre (wrist view: the plate's rim only at the
edge); the VLA hovers with the gripper closed (0.005) and never releases - it never SEES 'bowl over plate' (E27).
Residual error = ~2 cm tracking + rim-grasp offset. Next: wrist-camera alignment before the hand-back (feature shift between
the live wrist frame and the reference episode's wrist frame at success, with an image Jacobian estimated from the policy's
own motion).
## 22:53 carry_handback4 = v2 + local search (no release 25 steps after the hand-back -> nudge 2-3 cm, hand back again):
spatial_swap 0 3/5 (v2 2/5 on the same eps; the 3 successes came after 2 nudges), spatial_swap 4 3/5 (= v2).
carry_handback4 more: spatial_swap 0 eps 5-14 6/10 -> 9/15 (v2 5/15); 2 5/5 (v2 2/5); 9 4/5 (v2 2/5); 5 1/5 (v2 2/5).
VERIFY carry_handback2 spatial_swap 0: held-out 3/30 vs 0/30 (p=0.12), not promoted (dev 5/15: held-out states harder).
Requested VERIFY carry_handback4 on spatial_swap 0 and 9 (v2 requests for 4, 5 kept; 2 in progress).
## 23:10 VERIFIED (FIRST SWAP TASK): carry_handback2 spatial_swap 2: held-out 20/30 vs frozen 0/30 (p<0.001), PROMOTED.
carry_handback4 screens: spatial_swap 7 2/5 (v2 0/5); 1, 3, 6, 8 0/5 (tracking failures / plate onto the stove or the
cabinet spot). Pending verification: carry_handback4 swap 0 and 9, carry_handback2 swap 4 and 5.
## 23:20 VERIFIED: carry_handback2 spatial_swap 4: held-out 11/30 vs frozen 0/30, PROMOTED (second swap task).
## 23:27 VERIFIED: carry_handback2 spatial_swap 5: held-out 8/30 vs frozen 0/30 (p=0.002), PROMOTED (third swap task).
## 23:38 VERIFIED: carry_handback4 spatial_swap 0: held-out 8/30 vs frozen 0/30 (p=0.002), PROMOTED (v2 had 3/30: the
nudge-and-retry search helps on held-out states too). Requested (long shots, time permitting): approach_handback goal_swap 9
(dev 3/15), carry_handback4 spatial_swap 7 (dev 2/5).
## 23:45 VERIFIED: carry_handback4 spatial_swap 9: held-out 17/30 vs frozen 0/30, PROMOTED. spatial_swap promoted: 0, 2, 4, 5, 9.
VERIFY approach_handback goal_swap 9: held-out 4/30 vs frozen 0/30 (p=0.056), not promoted (first non-zero goal_swap result).

## 23:58 END-OF-SESSION STATE (read notes/SUMMARY.md first)
Held-out PROMOTED (frozen -> program, /30): goal_lan 7 1->29 (text) and 1->29 (in-network), goal_lan 0 11->26, 6 6->18,
8 0->25 (in-network), 9 15->26 (in-network); spatial_lan 1 0->22, 2 3->10, 3 1->24, 4 0->21, 5 0->24, 6 0->27, 7 0->24,
8 0->19, 9 0->20; spatial_swap 0 0->8, 2 0->20, 4 0->11, 5 0->8, 9 0->17.
Not significant: goal_lan 1 27->30, 2 22->26, spatial_lan 0 10->15, goal_swap 9 0->4. Pending: spatial_swap 7 (v4).
Unsolved: goal_lan 3, 5; spatial_swap 1, 3, 6, 8; goal_swap except 9.
Entry point for new suites: programs/candidates/auto.py + tools/precompute_canon.py (knowledge/recipes.md).
## 00:07 VERIFIED: carry_handback4 spatial_swap 7: held-out 18/30 vs frozen 0/30, PROMOTED (dev was only 2/5).
Final: 21 promoted results (20 distinct tasks): goal_lan 0, 6, 7 (x2: text and in-network), 8, 9; spatial_lan 1-9;
spatial_swap 0, 2, 4, 5, 7, 9. All verification requests processed.
## 00:14 VERIFY lexfacts goal_lan 4: held-out 24/30 vs frozen 23/30 (p=0.5), not promoted (strong baseline). Session closes
here; nothing running. Next session: start from notes/SUMMARY.md ("Next steps").

# SESSION 2 (2026-10-27, from 16:40). Operator: RAM tight -> ONE simulator job at a time.
## 16:45-17:18 goal_lan 3 by skill composition (programs/candidates/open_then_place.py; otp_* = env-var variants), all 0/5
Plan: sub-skill 1 'open the top drawer of the cabinet' (VLA), container located from the robot's OWN motion (turnaround point of
the reach = closed handle; pull vector = where the drawer came out), sub-skill 2 a trained bowl-pick instruction, program places.
Findings (eps 0-4 each, numbers = episodes):
- the opening sub-skill is reliable and self-measurable: pull 14-19 cm along +y in 5/5 (handle (0.02, -0.14..-0.16, 1.03)).
- switching straight to sub-skill 2 from where sub-skill 1 ended: the VLA never grasps the bowl (0/15 over 3 instructions; it drifts
  upward). Returning to the start POSITION only: it grasps the WINE BOTTLE (2/3 grasps) - the hand is still rotated ~100 deg
  after the pull. Restoring position AND orientation (OSC world-frame axis-angle, 1 <-> 0.5 rad): the VLA grasps the bowl 5/5.
  => COMPOSITION RULE: a sub-skill must start from the training start pose incl. orientation; the wrist view/state decide WHICH
  object is picked (contrast E17: images barely move the target in-distribution; out of distribution they do).
- program carry + release over the drawer: the bowl (rim grasp, qpos 0.002-0.008) slips during program carries (qpos -> 0.0003
  within ~20 steps; also at half speed and after the VLA's own 8 cm lift); when it survives, the bowl ends inside the drawer
  (1 ep, frames) but not 'in' by the predicate (rim grasp => bowl centre ~5+ cm off the hand; FRAC 0.5 too far out).
- moving across before clearing the drawer front pushes the drawer shut (diagonal carry); release-on-stall saves ~35 steps.
- VLA carry with 'put the bowl on top of the cabinet' (its trained path passes over the drawer) + program take-over near the
  drawer: 1/5 take-overs, bowl lands outside. Virtual frame for that skill (state shifted so its memorised place point maps to
  the drawer): erratic early releases (0/5).
- time budget is tight: open ~125 steps + return ~30 + pick ~50 leaves ~90 of 300.
Parked. What would be needed: a carry that keeps the grasp (the VLA's own) aimed at a new place point -> next: E37.
## 17:40 canon v15 (programs/candidates/canon_v15.py): spatial_lan 0 13/20 dev (frozen 2/10; v7 9/20) -> VERIFY requested
Found while testing an article-insertion rule: the v14 pipeline (= auto.py's *_lan choice) rewrote spatial_lan 0 to the WRONG
frame 'pick up the black bowl next to the plate ...' (0/10): the v12 frame-fill fallback treats every word after 'and' as a verb
slot, so the noun 'ramekin' ('the plate and ramekin') looked like an untranslated verb. v15 = v14 with (1) a dialect noun after
'and' no longer triggers the fallback, (2) canon.coord_article: 'the A and B' -> 'the A and the B' for a bare noun B (general
English determiner repetition; E25). Rewrite: 'pick up the black bowl between the plate and the ramekin and place it on the
plate' (= the trained wording: every word from the paraphrase or general grammar; flagged as in SUMMARY's transparency note).
v15 differs from v14 on NO other goal_lan / spatial_lan task (checked all 20), so verified results stand; auto.py now uses v15.
Sim: eps 0-9 4/10, eps 10-19 9/10. Note: even the exact trained wording gives only ~65% in the spatial_lan 0 scene (trained
spatial 0: 100%), so the rest is not language.
## 17:50 VERIFIED: canon_v15 spatial_lan 0: held-out 22/30 vs frozen 10/30 (p=0.002), PROMOTED (v7 was 15/30, n.s.).
spatial_lan: all 10 tasks promoted. Discovery: SIM trace inspection of auto.py's failure (ledger #9, knowledge/discoveries.md).
## 17:50 operator paper targets (prompts/explorer_extra.md): (1) discovery ledger -> knowledge/discoveries.md (method, data,
cost, seed or not, for every intervention); (2) gating ablations; (3) general entries for unseen compositions; (4) fixed
development panel scored per library version -> library/tools/panel.py (16 tasks: goal_lan 0,3,5,6,7,8; spatial_lan 0,1,4,7;
spatial_swap 0,1,2,7; goal_swap 1,9; eps 0-4; each version's own auto.py in an isolated copy; table in notes/panel.md).
Frozen panel total 5/80. v033 running.
New discovery tool: steerlib/levers.py (minimal sufficient intervention: proximal-L1 gradient search over MLP neurons of several
layers; support = the lever; install(ctx, sol) gives a per-chunk dose knob for state-dependent programs).
## E37 (lab/e37_destination_vector.py): a gradient-learned DESTINATION VECTOR works in the action expert, not in the VLM
Method: SEARCH (steer.lab.optimize_vector, 60 Adam steps through the 10 flow steps). Data: 18 holding-phase observations of
frozen trained spatial tasks 0-4 (3-6 episodes each); target = the policy's own chunk with its endpoint moved by D = +8 cm y
(bias spread over the first 30 steps). Test: 20 holding obs of tasks 5-9 (other scenes and instructions). Cost: ~4 min per site.
  site                 |v|   train gain  TEST gain  TEST orth   gripper change
  expert L0 all tokens 2.4   0.81        0.79       0.2 cm      0.015
  expert L4            3.1   0.66        0.66       0.6 cm      0.020
  expert L8            2.7   0.61        0.59       0.3 cm      0.005
  expert L12           2.6   0.64        0.63       0.3 cm      0.004
  VLM L2 / L8 / L14    1-1.5 0.03-0.06   0.02-0.06  0.1 cm
  VLM L8 / L14 state   0.2-0.3 0.00      0.00
(seed noise of the endpoint 0.47 cm). One vector fitted on 5 tasks moves the predicted place point by 79% of 8 cm on 5 OTHER
tasks with 0.2 cm off-axis error: the action expert has a near-task-independent motion code at its first layer. The same
search in the VLM moves nothing (<= 6%): the motion target is not steerable through the prefix by a single vector (cf. E12:
probe directions in the prefix are read-outs, not levers). Next: closed loop (destination shift or velocity bias?).
Also 17:55: canon_v16 goal_lan 8 9/10 (frozen 0/10 on eps 0-4 of the panel; v033 auto 0/5).
## E37b CLOSED LOOP (programs/candidates/dest_vector.py, trained spatial 1, eps 0-2, dose 1, gated on holding): the learned
expert-L0 vector is a DESTINATION SHIFT, not a velocity bias. The VLA picked, carried, aligned and RELEASED BY ITSELF at
y = 0.311 / 0.313 / 0.319 vs its memorised place point y = 0.240 (reference): +7.1 / +7.3 / +7.9 cm (wanted +8; offline gain
predicted 6.3), x within 1 cm. It stops and releases (no drift): a closed-loop internal destination knob, learned in ~4 min from
18 observations of OTHER tasks (spatial 0-4), applied to task 1. (Episodes took ~11 min each: the GPU was saturated by an
outside graphics workload from ~18:05; dose 2 not run yet.) Method: SEARCH (gradient) + SIM. Ledger #11.
GPU note 19:05: matmul 4 TFLOPS (normal ~50x more), policy chunk 4.4 s, env step 0.4 s; no CUDA process visible except
graphics clients (Firefox, GNOME). Operator notified. Simulator work is ~40x slower until it clears.
## E37c internal hand-back on spatial_swap 2 (programs/candidates/dest_swap.py, y-vector only, dose = tracked -15.6 cm / (8 cm x
0.92) = -2.1, gated on holding; 1 episode, GPU-starved): the hand moved toward the moved plate but only -8..-10 cm in y (of
-15.6) with +7 cm x drift, hovered and never released. A single vector is linear around dose 1 (E37b) but not at -2 with a sign
flip. -> E39: learn the whole map offset -> vector instead.
## E39 (lab/e39_destination_interface.py): a learned DESTINATION INTERFACE M (720 x 2) at expert L0, v = M @ (dx, dy), trained
on the policy's own chunks with random synthetic endpoint shifts in a 25 cm disc (3 per obs, N = 50 steps), trained spatial
tasks 0-4, 6, 8, test on 5, 7, 9. Batched forward (16 obs) because the GPU is time-sliced (9x throughput vs single obs).
First run (2 obs/episode): loss 0.177 -> 0.082 in 10 steps (45 s/step); restarted with 1 obs/episode, 50 steps.
E39 result (40 train obs, 50 steps, 24 min under GPU contention): loss 0.176 -> 0.047; random offsets in the 25 cm disc:
TRAIN gain 0.61 (median 0.61), off-axis 1.8 cm; TEST tasks 5/7/9 gain 0.59 (median 0.60), off-axis 1.7 cm, gripper change
0.017. Under-trained but direction-correct for ANY offset on unseen tasks; linear by construction, so programs divide the
wanted offset by the gain. Saved library/directions/dest_iface_L0.pt. Method: SEARCH (gradient, batched). Closed loop: running.
E39b closed loop, spatial_swap 2 ep 0 (IFACE=dest_iface_L0, GAIN 0.75, gated on holding): same end as the single y-vector run
(E37c): the hand goes to (0.14-0.18, 0.10-0.15) instead of the tracked goal (0.08, 0.07), hovers, never releases. Two different
levers ending at the same spot suggests an image-driven attractor in the VLA's final approach (E29), or a hard episode:
carry_handback2 also FAILS ep 0 of spatial_swap 2 (succeeds on eps 1, 4). Next closed-loop test on ep 1.
## E40 (lab/e40_jacobian_basis.py): CONTROL VIEW - the destination is a linear, shared 2-D code in the action expert; a
## closed-form interface (pseudo-inverse of the mean endpoint Jacobian) needs NO training and has gain 1.00
Method: DIS (Jacobian = one backward of the chunk endpoint per observation w.r.t. an additive vector at expert layer L, all action
tokens) + closed form. Data: 40 holding obs of trained spatial tasks 0-4, 6, 8 (1 per episode); test 18 obs of tasks 5, 7, 9.
Cost: ~1 min per layer (GPU time-sliced). Results (endpoint = summed clipped translation of the predicted chunk):
  layer  J consistency cos(obs, mean)  top singular values        pinv interface TEST gain / off-axis   8 cm     20 cm
  L0     0.93 (min 0.82)               0.200 0.183 | 0.058 0.038                                        1.00/0.3 0.97/0.7 cm
  L4     0.89 (min 0.75)               0.137 0.128 | 0.049 0.034                                        0.99/0.3 0.98/1.0
  L8     0.90 (min 0.79)               0.126 0.116 | 0.040 0.030                                        1.01/0.3 1.00/1.1
=> every observation shares the same Jacobian (cos 0.93) and it is effectively rank 2 (x, y): the expert's early layers carry a
task-independent planar motion code, controllable LINEARLY up to at least 20 cm. The closed-form v = pinv(J_mean) @ (dx, dy)
beats both gradient-trained levers (E37 vector gain 0.79, E39 interface 0.60) at a fraction of the cost: the control view is the
better discovery method here. Saved library/directions/dest_pinv_L{0,4,8}.pt ({"P": (720, 2), "Jm": (3, 720)}).
Closed loop on spatial_swap 2 ep 1 (dest_swap.py IFACE=dest_pinv_L0): running.
## 21:10 FIRST SUCCESS OF A PURELY INTERNAL SWAP CONTROLLER (programs/candidates/dest_swap.py -> dest_swap_fb.py)
spatial_swap 2 ep 1. The VLA performs every motion and the release itself; the program (a) tracks the plate in the image
(-15.6 cm in y), (b) while the robot holds the bowl, adds v = pinv(J_mean) @ cmd at expert L0 (E40 interface, cmd = tracked
offset), (c) near placing height corrects cmd every chunk by 0.5 x (goal - hand) (integral feedback on the lever INPUT).
Open loop (FB=0) on the same episode: y converged (0.09-0.10 vs goal 0.073) but x drifted +1 cm / 10 steps (0.13 -> 0.22), no
release (also ep 0, both levers). With feedback: x error -4.9 -> -3.5 cm, cmd (-10.6, -18.8) cm, success at step 135.
Method: DIS (E40 Jacobian) + PROG (feedback law) + SIM. Screening eps 0, 2-4 (carry_handback2 2/5 on eps 0-4; frozen 0/10).
dest_swap_fb v1 on spatial_swap 2 eps 0-4: 2/5 (eps 1, 2; = carry_handback2's 2/5 on these episodes; frozen 0/10). Failures:
ep 0 hand ends 1-2 cm from the tracked goal but the VLA never releases; ep 3 the feedback fired at the grasp (hand low, 14 cm
from the goal) and pushed cmd the wrong way, then ran away (hand at y 0.20); ep 4 no success. v2: feedback only within 10 cm
of the goal (FB_RADIUS) -> rerunning eps 0, 3, 4.
## E41 (lab/e41_reach_jacobian.py): the REACH target uses the same linear code
E40 on reaching observations (gripper open, first half of trained spatial episodes; 42 train / 18 test obs): J consistency cos
0.94 (min 0.87), rank ~2 (0.222 0.206 | 0.071), pinv interface TEST gain 0.92 at 8 cm (0.4 cm off-axis) and 0.92 at 20 cm (0.9 cm);
cos(J_hold, J_reach) = 0.87 (x), 0.86 (y). => one planar motion code at expert L0 serves reach and transport; the same
closed-form interface can retarget the GRASP (moved pick objects: goal_swap) and the place. Saved directions/reach_pinv_L0.pt.
dest_swap_fb v2 (feedback only within 10 cm): eps 0, 3, 4 still 0/3. Both inspected failures: the feedback brings the hand to
~1 cm of the tracked goal (t 211-241) and the VLA hovers without releasing (the carry_handback failure mode), then wanders.
v3 = v2 + a state-gated INTERNAL release: when the hand has stayed within 1.5 cm of the goal at placing height for 2 chunks,
push the gripper-switch neuron expert L4 #1855 (E28) with dose -2 (offline: the VLA's own gripper command on a holding obs goes
+0.99 -> -1.17; activation 81 per dose unit). Composition of two discovered levers (ledger #6 + #13), both gated by the state.
Running eps 0, 3, 4.
dest_swap_fb v3 on eps 0, 3: ep 3 SUCCESS (step 159), ep 0 fail. The release lever did NOT fire in either (ep 0 never settled
within 1.5 cm: final error (1.6, 4.8) cm; ep 3 succeeded by the VLA's own release), so ep 3's success is not credited to the lever
(policy sampling noise differs between runs). Tally on spatial_swap 2 eps 0-4 across v1-v3: eps 1, 2, 3 succeed = 3/5 (frozen
0/10, carry_handback2 2/5 on the same eps); ep 4 v3 running. 22:50 VERIFY requested (dest_swap_fb, spatial_swap 2): the
first program in which the VLA performs every motion and release itself on a swapped layout, steered only through an internal
closed-form destination interface (E40) with integral feedback.
dest_swap_fb v3 ep 4: fail -> spatial_swap 2 dev 3/5 (eps 1-3). Driver started the verification at ~23:10.
spatial_swap 4 ep 0 (v3): the VLA stopped at y 0.21 (memorised 0.242, goal 0.078: only -3 cm of the -16 cm shift in closed loop,
although the transport here comes from the drawer at y -0.10, z 1.25) and released there; v2/v3's 10 cm feedback radius never
engaged. -> dest_swap_fb2.py (v4, separate file so the verification of dest_swap_fb.py is not altered): feedback engages once
the transport is over (hand low AND > 10 cm from the grasp point), whatever the distance to the goal. Screening swap 4 eps 0-1.
v4 spatial_swap 4 ep 0: fail again, release at y 0.209 and NO feedback logged. Cause (a gating bug, i.e. evidence that the
WHEN matters): the lever is on only while the hand is above grasp height + 3 cm; in task 4 the bowl is picked from the drawer
(z ~1.10) above the plate (0.93), so the lever switched OFF during the descent and the VLA went back to its memorised place point
(-3 cm instead of -16). In spatial_swap 2 the pick is at table height, so the same gate kept the lever on. v4b: latch the lever
once engaged until the release. Running swap 4 ep 0.
v4b (latched lever) spatial_swap 4 ep 0: the destination lever now WORKS on this task too: the VLA carries the bowl from the
drawer to (0.09, 0.05-0.09) vs the tracked goal (0.086, 0.078) (v3 without latch: stopped at y 0.21) and hovers there; feedback
cmd (-2.4, -16.8) cm; no release (the release lever needs 2 chunks within 1.5 cm; hand error 2-4 cm ~ tracking error) -> fail.
Running REL_RADIUS 4 cm. Lesson: the release is the remaining bottleneck of every swap hybrid (carry_handback too).
00:14 v4b + REL_RADIUS 4 cm, spatial_swap 4 ep 0: SUCCESS at step 173. The release lever did NOT fire (no log): the VLA released
by itself once the latched internal destination + feedback brought the bowl over the moved plate. (v3 on the same episode: fail,
lever switched off during the descent.) dest_swap_fb2.py defaults now = this configuration (REL_RADIUS 0.04).
Internal swap controller, dev so far: spatial_swap 2 3/5 (dest_swap_fb, VERIFY running), spatial_swap 4 1/1 (dest_swap_fb2).

## 00:15 END OF SESSION 2 (driver deadline ~00:37). Nothing of mine running. Driver: verifying dest_swap_fb on spatial_swap 2.
Read notes/SUMMARY.md (session-2 block, next steps). Main results: spatial_lan 0 promoted (v15); auto.py = canon_v16; panel
tool (frozen 5/80, v033 35/80); E37-E41: a linear shared planar motion code at expert L0 with a closed-form interface
(pinv of the endpoint Jacobian, gain 1.00 on unseen tasks); internal swap controller (VLA does every motion and release).

# SESSION 3 (2026-10-30, from 20:08). GPU healthy again (86 TFLOPS). One simulator job at a time.
## 20:08-20:40 panel v056 (end of session 2): 40/80 (frozen 5/80, v033 35/80). Gains: goal_lan 8 0->3 (canon_v16),
spatial_lan 0 0->3 (v15), spatial_lan 4 2->3; losses within noise (goal_lan 6 4->3, spatial_lan 7 5->4). notes/panel.md.
## E42 (lab/e42_action_knobs.py): THE WHOLE ACTION IS A SET OF 8 INDEPENDENT CLOSED-FORM KNOBS AT EXPERT L0
Method: DIS (control view, extends E40). Jacobian of 8 chunk features (endpoint x/y/z over 50 steps; rotation rx/ry/rz summed
over the first 10 steps; mean gripper action of the first 10 steps; speed = |mean translation| of the first 10 steps) w.r.t. an
additive vector at expert L0/L4/L8 (all action tokens); phases reach / transport / pre-release (last 2 holding chunks) of trained
spatial successes (rec10 + none recordings), train tasks 0-4,6,8, TEST tasks 5,7,9. Cost: ~10 s per (phase, layer).
- consistency cos(obs, mean): x/y/z 0.89-0.94, grip 0.90-0.96, rz 0.80-0.85, rx/ry 0.65-0.76, speed 0.47-0.65.
- the 8 row-normalised mean Jacobian rows have singular values 1.34 ... 0.46-0.77: FULL RANK 8, nearly orthogonal.
- knobs P = pinv(J_mean) (720 x 8): moving one feature by a step (8 cm, 5 cm z, 0.3 rad, 1.0 grip, 0.3 speed) on UNSEEN tasks:
  diagonal gain 0.86-1.10 for every feature at L0 in every phase (e.g. transport L0: x .94 y .94 z 1.00 rx .89 ry .95 rz .96
  grip .95 speed .98), cross-talk mostly < 0.1 (speed knob leaks 0.1-0.3 into x/y and vice versa: speed is not independent of the
  endpoint, as expected). L4/L8 similar, gripper knob overshoots (1.2-1.8) there.
- E42b: knobs computed on SPATIAL scenes applied to libero_goal observations (other scenes, objects, tasks): diag 0.85-1.15
  (grip 0.93-1.15), max off-diagonal 0.3 (speed). The interface is scene- and task-independent.
=> A small set of closed-form knobs covering the whole action exists at the first expert layer; one backward pass per observation,
no training. Saved directions/knobs_{reach,transport,prerelease}_L{0,4,8}.pt ({"P": 720x8, "Jm": 8x720, "features"}).
## E43 (lab/e43_release_counterfactuals.py): WHAT DECIDES THE RELEASE (23 pre-release obs = last holding chunk of trained successes)
release_at = first step with gripper < 0 in the predicted chunk (base median 8, P(<10 steps) 0.57, P(any) 1.00).
  state x/y shifted 2/4/8 cm, z +3/+6 cm: median 6-11, P(any) 1.00 (no effect)
  wrist or agentview image translated 8/16/32 px: median 7-10 (no effect)
  wrist image from a transport chunk: 15; agentview from transport: 21; BOTH images from transport: 30 (P(<10) 0.00)
  eef position from transport: 18; whole state from transport: 21
=> the release is NOT a fine alignment test (robust to 8 cm state shifts and 32 px image shifts); it is a phase judgement from the
global context (both images, and a state far, ~15-20 cm, from the memorised place point). This fits the swap failure: the
hand hovers over a moved plate in a scene whose global context is not 'arrived' (E27: phase in both images).
## E44 (lab/e44_release_levers.py): the closed-form GRIPPER KNOB is a selective release lever; the single neuron is not
On holding obs where the VLA does not release (transport chunks; pre-release obs with transport images, base release_at 30-42):
  knob grip L0 dose -1.0: release at step 0 in 100% of obs, endpoint side effect 0.4-0.8 cm (dose -0.5: no release: threshold)
  knob grip L4 dose -1.0: 100%, 0.8-1.2 cm
  neuron expert L4 #1855 (E28) dose -2: 100% but endpoint moves 22-25 cm (dose -1: 17-26%, 8-12 cm)
=> the closed-form knob is ~30x more selective than the best single neuron: the single 'gripper neuron' is entangled with the
motion; the pinv direction holds the 7 other features fixed by construction. Method: DIS (E42) + comparison.
## 21:00 dest_swap_kb.py = dest_swap_fb2 with the 8-knob interface (x, y commanded; z, rotation, grip, speed held at 0 change) and
the release = gripper knob (REL_DOSE -1.5) gated on settling within 3 cm of the tracked goal for 2 chunks.
spatial_swap 2 eps 0-4: 4/5 (dest_swap_fb v1-v3 3/5 on the same eps; eps 0 and 4 failed with fb in every run, succeed now).
The release knob did NOT fire in any episode: the VLA released by itself in all 4 successes; ep 2 failed by an early self-release
4.7 cm off in x (tracked shift -20 cm vs -15.6 in the other eps: a tracking error). Hypothesis 'the old 2-column interface pushed
the gripper closed' REJECTED offline (its predicted grip change is -0.02). Difference fb -> kb not yet attributable (n=5);
screening kb on spatial_swap 0, 4, 5, 7, 9 (eps 0-4).
## 21:00-21:20 dest_swap_kb screening (eps 0-4): spatial_swap 4 2/5, 0 2/5, 5 1/5, 7 0/5, 9 0/5 (+ 2: 4/5). Failure anatomy
(traces): the VLA carries the bowl to ~3-7 cm of the tracked goal and hovers ~10 cm HIGH (z 1.06-1.10 vs place 0.96); fb2's
feedback gate (hand low) therefore never engaged; tasks 7/9 (x shifts -26 cm): hand stops at x -0.06..-0.12 and overshoots y;
swap 4: two early drops mid-air. The knob release fired in 6 episodes, one success 3 steps after it (swap 0 ep 3).
kb2 (3-D integral feedback when the hand stalls, z once within 4 cm): 0 0/5, 5 2/5, 9 1/5, 2 4/5 = 7/20, same as kb (7/20).
## VERIFIED 20:50 -> INDEX v059: dest_swap_kb spatial_swap 2 held-out 18/30 vs frozen 0/30 (PROMOTED). dest_swap_fb (2-column
pinv interface, same program otherwise) was 9/30: the 8-knob interface (holding z, rotations, gripper and speed fixed while x, y
move) doubled held-out success of the purely internal controller. (Not from the release knob: it never fired in dev successes.)
## E45 (lab/e45_knob_adapter_additivity.py): STEERING x ADAPTER ADDITIVITY (transport obs, test tasks 5,7,9)
With a stored LoRA adapter attached, the frozen-model knobs keep their gain and the effects add up:
  adapter                        knob diag (8 features)            additivity error per knob
  sp1_one_expert (expert q,v)    0.94 0.96 1.02 0.98 0.99 0.98 0.99 0.99   0.02-0.10
  sp1_one_vlm (VLM q,v)          0.92-1.00                                  0.01-0.09
  swap4_all_both (VLM+expert)    0.88 0.90 0.87 0.76 0.82 0.92 1.00 0.73    0.03-0.19 (speed)
  selftrain spatial_lan 0 (VLM)  0.89-1.00                                  0.00-0.03
=> adapters and the closed-form knobs compose linearly (additivity error mostly < 10%); the knob interface computed once on the
frozen model can be stacked on any adapter (largest gain loss 0.73-0.88 for the strongest two-site adapter).
## E46 dest_swap_mpc (model-predictive: per chunk predict the VLA's own 50-step endpoint, dose knobs so it ends at the goal):
spatial_swap 0 eps 0-1: 0/2, steady error (-6, -5) cm: the VLA's predicted 50-step endpoint already points 9 cm toward the goal
but the hand does not move -> the 50-step endpoint is not what is executed under 10-step re-planning. + COMMIT (execute 50 steps
once within 10 cm and the VLA plans a release): 0/10 (swap 0 and 2): commits fired at the start of the transport, releases 5-7
cm off. Discarded.
## E47 (lab/e47_procrastination.py): RECEDING-HORIZON PROCRASTINATION - the internal cause of the hover
On every near-goal holding chunk of the saved kb episodes (137 chunks), the VLA's predicted chunk with the episode's lever:
release planned at step 32-34 (median) in successes AND failures, P(release within the 10 executed steps) 0.00 / 0.11; planned
xy motion 1.7 cm in the executed 10 steps vs 13 cm over 50. Per episode the planned release_at stays FLAT across re-plans
(e.g. 34, 34, 31, 38, 32, 36, 34). Control (trained spatial successes, rec10, same analysis): the planned release COUNTS DOWN by
-10.2 steps per 10-step re-plan (e.g. 43, 32, 22, 13; 36, 25, 15, 5, 0): in-distribution the VLA keeps a coherent clock to the
release; under the steered swap the clock freezes and the release stays ~30 steps ahead forever. Together with E43 (the release
is a global-context phase judgement, robust to 8 cm state / 32 px image shifts), this is the mechanism of the release bottleneck.
## E48 (lab/e48_clock_knob.py): no linear clock. Feature 'clock' = sum_s sigmoid(4 g_s) (steps before the release); its Jacobian
at expert L0 is consistent (cos 0.94) but the response is BISTABLE: dose -2 nothing, -4 -> release at step 0 for every obs,
+4 -> no release; it never shifts the release by a graded number of steps, and advancing it does not bring the planned motion
forward. The gripper timing at L0 is a switch (consistent with the threshold of neuron #1855, E28), not a clock.
## E49 (lab/e49_early_knobs.py): knobs on the EXECUTED motion. Features: displacement over the first 10 steps (x10, y10, z10),
rotation (first 10), grip. pinv at expert L0 (transport + prerelease obs): consistency cos 0.70-0.91 (lower than the endpoint
rows), but gain 0.87-0.89 on unseen tasks for 1-5 cm commands (off-axis 0.05-0.3 cm), 1.17-1.20 on swap hover chunks; reach
version gain 0.93-0.94. Saved directions/early_{transport,reach}_L0.pt (P 720 x 7).
## dest_swap_v (endpoint knobs for the transport, executed-motion deadbeat knobs for the final approach, gripper-knob release):
spatial_swap 9 2/5 (kb 0/5), spatial_swap 0 0/5: the hand reached within 1.5 cm of the TRACKED goal and the release fired, but
the wrist frames show the bowl landing on the plate rim and sliding off: tracking + rim-grasp offset ~4-5 cm. dest_swap_vh (v +
virtual-frame hand-back + internal nudge-and-retry): 0 0/5 (slow final approach, time out after hand-back/nudge cycles), 9 2/5.
On these two tasks the program-carry hybrid carry_handback4 stays better (held-out 8/30, 17/30). Controller tuning stopped here.
## 21:10 dest_swap_kb spatial_swap 2 eps 5-19 (saved obs): 6/15 -> dev 10/20 (held-out 18/30).
## E50 SELF-DISTILLATION OF THE INTERNAL CONTROLLER INTO AN ADAPTER (steering x adapter)
Data: the 6 kb successes among eps 0-9 of spatial_swap 2 (92 chunks; the VLA's OWN actions, steered internally by the knob lever).
Adapter: rank-8 LoRA on the action expert's q/v (tools/train_adapter.py, KEEP_LABEL=1: original instruction), 300 steps, ~25 s.
Offline (lab/e50_distil_offline.py, holding chunks of UNSEEN kb episodes 10-19, lever off): the adapter alone reproduces 0.65 of
the lever's place-point shift (IQR 0.55-0.70); on other tasks with the same plate move (spatial_swap 4 / 5) 0.31-0.41;
adapter + full lever 1.5 / 1.2-1.3 of the lever shift (additive, E45 -> overshoot). 600 steps: slightly less (0.56). VLM+expert
adapter: 0.62.
SIM, spatial_swap 2, unseen eps 10-19 (frozen 0/10):
  adapter alone (programs/candidates/adapter.py, STEER_ADAPTER=kbdistil_swap2_expert, 10-step chunks)   9/10
  teacher dest_swap_kb (same eps)                                                                        4/10
  kb + adapter, lever dose scaled 0.35 (dest_swap_kba.py)                                                5/10
=> the student beats its teacher: 6 self-generated successes of a purely internal controller, distilled in 25 s, make the VLA
alone solve the swapped layout 9/10. Contrast session 1: an adapter distilled from 7 PROGRAM-CARRY hybrid successes gave 1/10:
what makes the distillation work is that every training action is the VLA's own (only its internal destination was steered),
so the adapter only has to learn a destination shift, not a foreign motion style. Combining adapter + scaled lever did not add
(5/10): the lever (tracking errors, feedback) now only perturbs a policy that already knows where to go.
VERIFY requested 21:35 (programs/candidates/kbdistil_swap2.py, held-out 20-49). Running: per-task adapters from 1-2 kb
successes (spatial_swap 4, 0, 5) and cross-task transfer of the swap-2 adapter (swap 4, 5).
## E52 (lab/e52_adapter_what.py): what the distilled adapter learned. Endpoint shift caused by the adapter on holding chunks:
swap obs -4.4/-10.4 cm (x/y); TRAINED-layout obs (plate at its trained spot) -2.1/-9.1; swap state + trained images -3.3/-9.3;
trained state + swap images -3.7/-10.4; swap obs with another instruction (spatial 5) -1.1/-5.1. => a memorised destination
shift tied to the instruction, barely modulated by the images (11.4 vs 9.5 cm): the adapter re-memorises the place point for
this task (like the policy's original training), it does not learn to read the plate from the image.
## 22:05 VERIFIED: kbdistil_swap2 (adapter alone, self-distilled from 6 kb successes) spatial_swap 2 held-out 28/30 vs frozen
0/30 (PROMOTED, v062). Best swap result of the project (carry_handback2 20/30, teacher dest_swap_kb 18/30, dest_swap_fb 9/30).
## E51 sample efficiency / iterated self-distillation (sim, unseen eps 10-19, frozen 0/10 everywhere)
round 1 (teacher kb successes only):   swap 4: 2 eps -> 3/10   swap 0: 2 eps -> 1/10   swap 5: 1 ep -> 1/10   swap 2: 6 eps -> 9/10
cross-task: swap-2 adapter on swap 4 0/10, on swap 5 2/10.
round 2 (5 successes each = teacher kb eps 0-9 + round-1 student successes on eps 0-9; student dev rates 2/10, 2/10, 2/10):
   swap 4 0/10 (round 1: 3/10), swap 0 1/10, swap 5 4/10.
Round-2 swap 4 failures: grasp fine, carries to y ~0.10 (goal ~0.08), hovers at z 0.97-0.99, no release (E47 pattern).
=> 6 successes of the right task are enough on swap 2; on 4/0/5 the teacher itself is weak (20-40%) and pooling 5 successes did
not reliably improve: noisy (10 eps per arm) and the students inherit the hover.
## adapter_ra.py: ADAPTER (where) x RELEASE ASSIST (when), gated on the VLA's OWN plan. Each chunk after the transport, one
extra forward pass gives the VLA's planned release_at; if it does not count down (>= previous - 5, incl. 'none planned') while
the hand stalls (< 1.5 cm per chunk) for 2 chunks, the closed-form gripper knob fires. No tracking or reference.
v1 (STRICT: a release must be planned): swap 4 2/10 (adapter alone 0/10); fired in 2 eps, both succeeded 2 steps later.
v2 (relaxed, 'none planned' counts as frozen), eps 10-19: swap 4 2/10 (fired 7, 2 successes right after), swap 5 3/10 (alone
4/10; fired 3, all failures), swap 0 1/10 (= alone), swap 2 9/10 (= alone; fired once, in the failure).
=> the assist turns some hovers into placements (all its successes are causally attributable: success 2 steps after firing), but
when the adapter's place point is off by > 3 cm, a release there fails: precision of WHERE, not WHEN, is now the limit.
## 22:20 GRASP RETARGETING, swap_pp.py (reach knobs knobs_reach_L0 dosed by the tracked pick offset until the grasp; then the kb
place controller): goal_swap 9, 1, 8, 2, 4 eps 0-4: 0/25. The internal reach shift works: the VLA grasps at the moved pick
location in most episodes (tracked pick offsets match the known moves: goal_swap 1 (-13.2, -5.5) vs true (-11, -5); 8 (3.6,
9.6) vs (4, 13); 9 (12.9, 3.0) vs (11, 5); grasps logged in 21/25 eps). Failures: place tracking (goal_swap 8 true (-25, -3) ->
tracked (18, -15), (-14, 18), (-47, -43); 9: 22-34 cm, inconsistent across eps) and objects dropped 20-40 steps after the
grasp. goal_swap stays a perception problem (destination tracking); the internal pick half of the full controller works.
## 22:45 multi-task self-distilled adapter (kbdistil_multi4: 21 pooled successes of swap 2/4/5/0, 600 steps), eps 10-19:
swap 2 5/10 (per-task 9/10), 4 3/10 (per-task 3/10 r1, 0/10 r2), 5 6/10 (per-task 4/10 r2), 0 0/10 (1/10): 14/40 vs per-task
14-17/40. Sharing helps the task with the fewest own successes (5) and costs the best one (2): no free lunch from pooling.
## GATING ABLATION (paper target 2): dest_swap_kb with GATE=always (lever on from the first chunk) on swap 2 eps 10-19: 0/10 vs
4/10 gated on holding (same episodes, same lever). The always-on destination lever also moves the REACH (shared planar code,
E41): the grasp misses. WHEN the internal lever acts is decisive. (Session 2: open loop 0/2 vs feedback 3/5; v3 lever switched
off during the descent 0/1 vs latched 1/1.)
## swap 7 self-distillation with another internal teacher: dest_swap_v (executed-motion knobs; all actions the VLA's own) eps 0-9:
3/10 (swap 9: 0/10, earlier 2/5); adapter from the 3 successes (vdistil_swap7_expert): unseen eps 10-19 2/10 (frozen 0/10).
Sample-efficiency curve of self-distillation (swap tasks, unseen eps): 1 success 1/10, 2 -> 1-3/10, 3 -> 2/10, 5 -> 0-4/10,
6 -> 9/10 (swap 2), pooled 21 (4 tasks) -> 0-6/10 per task.
## E53 (lab/e53_bank_keys.py): retrieval keys for an AdapterBank (which stored adapter fits this scene? trained vs swap layout of
the same task share the instruction). First-chunk VLM activations, nearest class mean, 10 classes (trained/swap x 5 tasks):
mean-pooled image tokens 0.82-0.84 (14-16 same-task layout confusions /90); language 0.76-0.87; un-pooled agentview tokens
(64 x 960) L2 0.97 (3 confusions), L8 0.93, L14 0.96. The layout lives in which token sees what, not in the pooled vector.
## 23:00-23:25 goal_lan 3 by COMPOSITION with the knobs (programs/candidates/open_knob_place.py): sub-skill 1 'open the top drawer
of the cabinet' (VLA; handle and pull located from the robot's own motion, as open_then_place), return to the start pose
(position + orientation), sub-skill 2 = the VLA's OWN trained carry 'put the bowl on top of the cabinet' whose memorised place
point (reference libero_goal__4) is moved by the E42 knobs (x, y, z) into the self-located drawer (handle + FRAC x pull,
handle z + DZ), feedback when slow, gripper knob after settling. eps 0-4: 0/5 (FRAC 0.5), grid FRAC 0.3/0.2 x DZ 0.06/0.09: 0/20.
What works: the drawer opens 4/5 (pull 16-18 cm), the VLA grasps the bowl after the pose reset and its OWN carry keeps the rim
grasp (session 2's program carries dropped it) and is retargeted by the knobs: ep 1 hand 0.6 cm (xy) from the drawer target,
release by the VLA itself. What fails: the bowl lands in front of / on the front wall of the drawer and ends tilted (frames):
the rim grasp holds the bowl several cm off the hand, so a hand-centred target misses a drawer interior ~10 cm deep.
Parked: needs the bowl's offset relative to the hand (e.g. from the wrist image) - a placement-precision problem, not steering.
## 22:50 E54 / CORRECTION OF THE 'RELEASE BOTTLENECK'
E54 (lab/e54_student_release.py): on the TEACHER's near-goal chunks (swap 2 eps 10-19) the distilled adapter plans NO release in
85% (frozen+lever: release planned at ~26, 17% within 10 steps): it does not want to put the bowl down where the teacher hovers
(3-7 cm off its own learned place point). E54b: in the STUDENT's own successful rollouts (eps 10-14, 5/5) the predicted chunk
plans no release either (release_at 50 at almost every re-plan). Then how do they succeed? Gripper state at the success step:
student 0.0015-0.0023, teacher kb 0.0019-0.0022, frozen VLA on TRAINED spatial 2 0.004-0.007 = STILL CLOSED in every success.
=> LIBERO's success check fires as soon as the HELD bowl rests on the plate; the episode ends before any release. The bottleneck
of the swap programs is the DESCENT onto the target, not the release: failing episodes hover 4-10 cm high (kb: z 1.06-1.10 vs
place 0.96; round-2 swap-4 adapter: 0.97-0.99 vs 0.93) and never lower the bowl. Re-read of earlier numbers: E47 successes plan
-8.5 cm of descent over 50 steps vs -1.7 cm in failures; the release-assist successes (adapter_ra) came from DROPPING the bowl from
~4 cm above the plate. E43/E44/E47/E48 remain correct as statements about the VLA's gripper plan (and the gripper knob is still a
selective release lever, e.g. for tasks whose predicate needs a release), but the hover's cause for success is the missing
descent (the 'frozen countdown' of the release is a symptom of the same 'not arrived' state). Next: a DESCEND assist (z knob).
## 23:35 VERIFIED: kbdistil_all_swap4_descend (adapter from 6 self-generated successes + descend assist) spatial_swap 4 held-out
10/30 vs frozen 0/30 (PROMOTED, v069; program-carry hybrid carry_handback2 11/30).
## kb3 = kb + descend assist (z knob when stalled after the transport), eps 0-4: swap 4 3/5 (kb 2/5), 0 0/5 (2/5), 5 1/5 (1/5),
7 0/5, 9 0/5. Descending only helps where x/y is right (swap 4); on 0/7/9 the tracked x/y is off by 3-7 cm (bowl on the rim).
## E55 (lab/e55_knob_sparsity.py): the knobs are DENSE. Greedy OMP of each knob column with expert-L0 down-projection columns
(2048 neurons): 1 neuron 1-5% of the knob's gain, 4: 6-12%, 16: 17-29%, 64: 45-59%, 256: 84-94% (cos 0.96-0.98). The motion code
lives in directions spread over ~10% of the neurons, not in single neurons (cf. E44: the 'gripper neuron' is entangled).
## dest_explore.py (no perception: fixed internal destination offsets on a 5x5 grid of +-24 cm while holding + descend): spatial_swap
1 eps 0-19: 0/20. Frames: in spatial_swap 1 the bowl to pick and the plate EXCHANGED places (the pick moved too), so place-only
exploration cannot work there; a pick + place search (4-D) is too costly per episode. Parked.
## 00:20 LIBRARY REUSE BY RETRIEVAL (programs/candidates/swap_bank.py; keys lab/e56_bank_keys_build.py -> adapters/bank_keys.pt)
AdapterBank (steer.lora) holding the 3 self-distilled swap adapters (spatial_swap 2, 4, 5) behind one set of LoRA slots. At the
first chunk the program reads the VLA's own VLM-L2 agentview-token activations (un-pooled, E53) and retrieves the nearest of 6
class keys (trained 2/4/5 -> adapter OFF, swap 2/4/5 -> its adapter + descend assist); it never reads suite or task id. Keys from
dev eps 0-9; test eps 10-14 (first try had a bug: a capture hook that returned the stored tensor replaced the layer output).
Retrieval: 30/30 correct (margins 0.009-0.10). Success: spatial_swap 2 5/5, 4 3/5, 5 3/5 (frozen 0/5 each); TRAINED spatial 2
5/5, 4 3/5, 5 3/5 (adapter off = frozen VLA; frozen baseline 0.8 / 0.6 / 0.9 on 10 eps). => the same instruction gets the
memorised-layout adapter only when the network's own image activations say the layout is the swapped one: safe conditional
reuse decided from an internal signal (paper target 2: WHERE = which adapter; target 3: reuse).
## 00:30 VERIFIED: kbdistil_all_swap5 (adapter alone, 10 self-generated successes) spatial_swap 5 held-out 13/30 vs frozen 0/30
(PROMOTED, v070; carry_handback2 8/30). Registered in adapters/registry.json -> auto.py uses it for spatial_swap 5.
## E57 (lab/e57_foreign_actions.py): why self-distillation works on internal-controller data and not on program-carry hybrids.
Frozen-VLA flow-matching loss (4 seeds) on the training chunks: trained spatial 4 (frozen successes) reach 0.12 / carry 0.08;
swap 4 kb successes (internal knob controller) reach 0.16 / carry 0.58; swap 4 carry_handback2 successes (session 1 hybrid
adapter data) reach 0.52 / carry 1.07. The internal controller's carries are 'off-policy' only in WHERE they go (loss 0.58), the
hybrid's are foreign motions (1.07, and its saved hand-back phases add foreign states): a rank-8 adapter learns the first (28/30
held-out on swap 2) but not the second (1/10, session 1).
## 00:25 panel v071 running (auto.py: spatial_swap 2 -> adapter via registry; the other swap tasks unchanged).
## E58 (lab/e58_destination_entry.py): the natural destination does NOT travel through the expert MLP outputs. Same holding obs (goal
scene), instruction A vs B with different destinations (stove / plate / top of the cabinet; 54 pairs with > 3 cm endpoint change):
patching ONLY the expert L0 (L4, L8) MLP output of run B into run A reproduces -0.11 (-0.04, -0.00) of the destination change;
its knob-subspace part the same, the rest 0. => the memorised destination is re-read from the prefix through cross-attention
(E23: destination words read at expert L7/L11), not carried in the MLP stream; the E42 knobs are a CONTROL INPUT that overrides
the plan from the residual stream (linear, shared), not the natural pathway. Consistent with E52 (the adapter, acting on q/v
projections, i.e. on what attention reads, re-memorises the destination) and E37 (VLM-layer vectors cannot move it).
## E59 (lab/e59_merge_adapters.py): COMPOSITE of two self-distilled adapters by weight-delta merging (library/composites/
swap2_swap5_merged.pt = sum of scale*B*A of kbdistil_swap2 and kbdistil_all_swap5). Offline, holding chunks of unseen kb eps 10-19,
fraction of the task's lever shift reproduced: swap 2: own 0.67, the swap-5 adapter 0.38, merged sum 0.92, average 0.53;
swap 5: own 0.48, swap-2 adapter 0.46, merged sum 0.90, average 0.50. The two adapters learned largely the SAME correction (the
plate moves to the same spot in both layouts: tracked -15.6 / -15.5 cm y) and their deltas add: the merged composite is closer to
the full shift than either alone. (Offline in-place bf16 add/subtract is not bit-exact: use ctx.edit_weights in programs.)
## E60 (lab/e60_descent_counterfactuals.py): WHAT GATES THE DESCENT (the real placing bottleneck). Near-goal holding chunks of kb
episodes with the lever on; planned descent in the executed 10 steps (z10) / 50 steps:
                                      kb FAILURES (n=43)     kb SUCCESSES (n=26)
  as is (lever)                        -0.1 / -2.4 cm         -2.2 / -9.4
  virtual-frame state (eef - delta)    -4.0 / +0.8            -7.1 / -4.3
  trained-layout pre-place images      -3.5 / +5.6            -5.7 / +1.6
  both                                 -1.5 / +8.9            -3.5 / +5.7
  virtual-frame state, lever off       -3.7 / +0.2            -6.2 / -4.5
(+ over 50 steps = down then back up: a complete place-and-lift plan.) => in the hovers the VLA does not descend because neither its
proprio state nor its images say 'at the memorised place point'; either one alone restores an immediate descent. This is why the
virtual-frame hand-back hybrids work (carry_handback), why the internal destination lever alone hovers (the hand moves, the state
stays 'elsewhere'), and why the z-knob descend assist (or re-memorising the place point by self-distillation) fixes it.
## 23:32 PANEL v071 (auto.py with the adapter registry: spatial_swap 2 -> self-distilled adapter): 40/80 = v056 (40/80; frozen 5/80,
v033 35/80). Differences are within noise (goal_lan 8 3->4, goal_lan 7 5->4, spatial_swap 0 3->2). The session's gains are not
visible on the fixed panel: they are on tasks outside it (spatial_swap 4: 10/30, 5: 13/30 held-out) or on held-out states of a
panel task that is already 5/5 on eps 0-4 (spatial_swap 2: 20/30 -> 28/30 held-out).
## 23:55 composite + ablations (sim, eps 10-19, frozen 0/10)
- MERGED composite (E59 sum of the swap-2 and swap-5 adapter deltas, composite_apply.py): spatial_swap 2 1/10 (the swap-2 adapter
  alone 9/10), spatial_swap 4 1/10. Traces: grasps fine, then carries 7-10 cm PAST the plate in -y (y 0.00..-0.07 vs ~0.07) and
  hovers: both adapters encode the same correction, the sum doubles it. The offline 'fraction of the lever shift' (0.92) was
  measured on the teacher's mid-transport states and missed the closed-loop overshoot. Lesson: merge adapters that encode the
  SAME correction by averaging, different corrections by summing; validate merges in closed loop.
- FIXED vs ADAPTIVE dose (paper target 2): dest_swap_kb with FB=0 (lever dose = tracked offset, no feedback) spatial_swap 2
  0/10 vs FB=0.5 4/10 (same eps). With WHEN (always-on 0/10) this gives two clean ablations on the same 10 episodes.
- Descend assist WITHOUT the stall gate (fires 1 chunk after the hand moved 10 cm): swap 4 4/10 = gated 4/10: for the descent the
  stall gate does not matter (n=10).
## 00:15 kb4 (kb transport + virtual-frame hand-back when stalled, lever off): swap 0 1/5, 9 0/5, 7 0/5, 2 3/5: no gain; on 7/9 the
internal transport does not get close enough (x shifts ~26 cm). kb3 on spatial_swap 3/6/8: 0/15 (tracking). goal_swap 1/9 first
frames: several large objects move (cabinet, rack/stove, bottle/bowl): perception problem, parked.
## E61 (lab/e61_descent_radius.py): CAPTURE RADIUS of the descent gate. Failed-hover chunks with the believed eef moved toward the
memorised place point by alpha x delta: planned descent in the executed 10 steps vs believed distance to the memorised place point:
0-2 cm -4.0 cm (P(descend) 0.67), 2-4 -5.5 (0.84), 4-6 -6.6 (0.84), 6-9 -5.6 (0.75), 9-13 -2.9 (0.64), 13-20 -0.8 (0.32), 20-40
+3.6 (0.00). => the VLA descends to place when its proprio state is within ~10 cm of its memorised place point; the swap shifts
(15-26 cm) put the real hand outside this radius, so an internal destination lever that moves only the hand hovers, while a
virtual frame, a z knob, or an adapter that re-memorises the place point (E52) gets it down.
## E62 (lab/e62_adapter_layers.py): where the self-distilled adapter writes the destination (kbdistil_swap2, LoRA q/v on all 16
expert layers; holding chunks of unseen eps 10-19; full adapter shift (-2.3, -10.1) cm). Adapter kept in ONE layer: 0.02-0.12 of
the shift (max L14 0.12, L0 0.10, L11 0.09); ONE layer removed: 0.83-1.01 (largest costs L11 0.83, L14 0.84, L13 0.88, L0 0.89);
odd (cross-attention) layers only 0.43, even (self-attention) only 0.49 (additive); q only 0.28, v only 0.66.
=> the learned correction is distributed over the whole expert and mostly in the VALUE projections (what is read, not where
attention goes), with the destination-reading cross-attention layer L11 (E23) among the largest contributors. Contrast E42: the
knob interface concentrates the same kind of change in one additive vector at L0.
## 00:30 SAMPLE-EFFICIENCY CURVE of self-distillation, spatial_swap 2 (adapters from subsets of the 6 kb successes of eps 0-9,
300 steps each; unseen eps 10-19; frozen 0/10): k=1: 5/10 (ep 0, 16 chunks), 8/10 (ep 3, 17 chunks); k=2: 9/10 (eps 0,1),
9/10 (eps 4,5); k=3: 6/10 (eps 0,1,3); k=6: 9/10. => ONE self-generated success of the internal controller already teaches the
frozen VLA the new layout at 50-80%, two at 90% (task-dependent: on swap 4/0/5 1-2 successes gave 1-3/10, E51). This is the
'one-shot fine-tuning' comparison point the mission asks for, reached from the VLA's own steered behaviour (no demonstration).
## 00:50 COMPOSITION ON AN UNSEEN TASK COMBINATION (paper target 3; programs/candidates/compose_lan_swap.py). The swapped layout of
spatial_swap T given the PARAPHRASED instruction of spatial_lan T (paraphrase x layout: never used in development; success depends
only on the layout). Dev eps 10-19, frozen with the original instruction 0/10:
  task 5 ('grab black bowl on ramekin and set it on plate'): paraphrase only 0/10, paraphrase + layout adapter 0/10,
         canon_v16 rewrite + layout adapter 7/10 (rewrite = 'pick up the black bowl on the ramekin and place it on the plate')
  task 2 ('lift the black bowl from the table center and put it on the plate'): 0/10, 2/10, canon + adapter 1/10 (rewrite 'pick up
         the black bowl ON the table center ...' != trained 'from table center': the language entry is the weak link, as on
         spatial_lan 2 alone, 10/30 held-out)
=> two library entries learned on different perturbation types (language: general rewrite rule; layout: self-distilled adapter)
compose on a combination neither saw, and neither works alone (E52: the adapter's shift is tied to the trained wording).
VERIFY requested (spatial_swap 5, MODE canon_adapter; the adapter never saw eps 20-49).
## 00:20-00:45 spatial_swap 3/6/8 frames: the plate trades places with ANOTHER bowl (6, 8) or the cabinet and plate move (3);
spatial_swap 1 = pick bowl <-> plate exchange. Exchange hypothesis (offsets from the reference pick/place points only, no tracking):
- swap_pp.py HYP=exchange (reach knobs, then endpoint place lever): 0/5; the VLA grasps the exchanged bowl, but the ~28 cm place
  shift is beyond the endpoint lever's closed-loop range (hand stops ~15 cm short, as on swap 7/9).
- swap_vel.py (reach knobs, then executed-motion 'velocity' knobs deadbeat on the VLA's own 10-step motion for the whole transport):
  v1 0/5: after the off-memory grasp the VLA does NOT lift, it drags the bowl along the table (lift gate never opened); in 2/5 the
  hand still reached 2-4 cm of the goal. v2 (engage on holding, carry height +8 cm via the z10 knob): 0/5, the bowl is dropped in
  4/5 during the internally driven carry; ep 1 ends 3.7 cm from the goal, holding, no contact success. Parked.
Lesson: the internal levers steer the VLA's motion well within ~15-20 cm of its memorised behaviour; beyond that (28 cm, off-memory
grasps) its grasp-keeping and lifting break down - the same regime where the program-carry hybrids also fail (swap 1: 0/5).
## 00:55 language self-distillation, spatial_lan 2 (weakest language task, canon 10/30 held-out): expert q/v adapter from 3 canon_v7
successes (eps 1, 4, 8; 6 chunks of 50 steps), labelled with the RAW paraphrase; test = raw paraphrase + adapter, no rewrite:
unseen eps 10-19 3/10 (= the canon_v7 teacher 3/10 on the same eps; canon_v16 eps 0-9 3/10; frozen 0/10). The student equals
the teacher here (3 successes); on swap 2 it surpassed it (E50). (In-sample eps 0-9: 4/10, not counted.)
## 00:28 VERIFIED: compose_lan_swap (canon_v16 rewrite of the spatial_lan 5 paraphrase + the self-distilled swap-5 adapter) on
spatial_swap 5: held-out 10/30 vs frozen 0/30 (PROMOTED, v076; the adapter with the trained wording: 13/30). Composition of two
library entries learned on different perturbation types holds on held-out states of an unseen combination.
## 00:30 round 3 of iterated self-distillation: the verified students generate data on dev eps 0-19 (swap 5 adapter alone, swap 4
adapter + descend), pool with the teacher successes, retrain, verify.
## 00:50 BOOTSTRAPPING FROM ONE SUCCESS (spatial_swap 2): the adapter distilled from ONE teacher success (se_swap2_k1a, kb ep 0;
unseen eps 10-19 5/10) run on dev eps 0-9 with --save-obs: 7/10; retrained on those 7 + the original success (8 eps, 142 chunks,
300 steps; se_swap2_k1_boot): unseen eps 10-19 7/10 (from 5/10). One steered success -> 5/10 -> one round of the model's own
experience -> 7/10 (6 teacher successes: 9/10). Round 3 on swap 4/5 (students' own successes pooled: 14 / 20 eps) sent to
verification (kbdistil_r3_swap4_descend, kbdistil_r3_swap5).
## 01:00 swap 0 student (kbdistil_all_swap0 + descend) on dev eps 0-19: 1/20 - too weak to bootstrap; swap 0 stays with
carry_handback4 (8/30). VERIFIED round 3 swap 4 (kbdistil_r3_swap4_descend, 14 self-generated successes): held-out 10/30 = round 2
(10/30, 6 successes): more of the students' own data did not help on swap 4.
Held-out GATING ABLATIONS requested (paper target 2), same tracking and lever as dest_swap_kb (18/30): dest_swap_kb_fixeddose
(gated on holding, fixed dose, no feedback) and dest_swap_kb_always (lever on from the first chunk, fixed dose).
## E63 (lab/e63_knob_flow_steps.py): WHEN IN THE DENOISING the knobs act. Expert L0 MLP runs once per flow step (10 per chunk;
step 0 = t 1 pure noise, step 9 = t 0.1). Knob gain on unseen transport obs when applied only at a subset of steps:
           all   first1 first3 first5  last5  last3  last1 | single steps 0..9
  y        0.94  0.01   0.02   0.05    0.89   0.83   0.57  | .01 .01 .01 .01 .02 .02 .04 .07 .18 .57
  z        1.00  0.01   0.02   0.06    0.94   0.87   0.58  | .01 .01 .01 .01 .02 .03 .05 .09 .20 .58
  grip     1.11  0.00   0.00   0.02    1.03   0.96   0.73  | .00 .00 .00 .00 .00 .00 .01 .01 .05 .73
=> perturbations in the first half of the flow are erased by the later steps (the flow is contractive toward the policy's own
plan); the knobs act as a late output correction (last 3 steps ~90%). Consistent with E58 (the plan is re-read from the prefix at
every step) and with the closed-form knobs being a control input rather than a rewrite of the plan. Practical: a knob can be applied
at the last 3 flow steps only with ~90% of its effect.
## E64 (lab/e64_destination_flow_steps.py): the NATURAL destination is also read at the end of the flow. Goal-scene holding obs,
instruction A vs B (54 pairs with > 3 cm endpoint change); B's prefix KV cache swapped in for A's only at a subset of the 10 flow
steps (denoise_step patched). Fraction of the A -> B destination change: all steps 1.00 (sanity), first 1/3/5 steps 0.01/0.02/0.06,
last 5/3/1 0.94/0.82/0.40; single steps 0-9: .01 .01 .01 .01 .02 .03 .04 .08 .18 .40.
=> where the robot goes is decided in the last ~3-5 denoising steps, both when the policy reads it from the instruction (E64) and
when the closed-form knob overrides it (E63); the first half of the flow is instruction-independent and washed out. Interventions
on the action expert (knobs, cache edits) can be restricted to the last steps; the early steps carry a generic motion prior.
## 00:56 VERIFIED round 3 swap 5 (kbdistil_r3_swap5: 20 self-generated successes = teacher + round-1 student + the verified round-2
student's own successes on dev eps): held-out 18/30 vs frozen 0/30 (PROMOTED, v079); round 2 13/30. Learning curve of iterated
self-distillation on spatial_swap 5: 1 success 1/10 (dev) -> 5: 4/10 (dev) -> 10: 13/30 (held-out) -> 20: 18/30 (held-out).
On swap 4 the same step gave nothing (6 -> 14 successes: 10/30 -> 10/30). registry.json now points swap 5 to the round-3 adapter.
## E66 (lab/e66_adapter_flow_steps.py): the self-distilled adapter also acts at the END of denoising. LoRA switched on only at a
subset of the 10 flow steps (spatial_swap 2 holding chunks, unseen eps): first 5 steps 0.05 of its shift, last 5 0.81, last 3 0.63,
last 1 0.28; single steps .01 .01 .01 .01 .01 .02 .03 .05 .11 .28. Same profile as the knob (E63, slightly more spread) and the
instruction (E64): in this policy WHERE TO GO is set in the last ~5 of 10 flow steps by every route we found (reading the
instruction, the closed-form knob, the learned adapter); the first half of the flow is a generic, instruction-independent prior.
## 01:30 PANEL2 (tools/panel.py panel2 <version>: spatial_swap 4, 5, 9, eps 0-4; outputs/panel/<v>/panel2.json): frozen 0/15,
v056 8/15 (carry_handback4 everywhere), v080 8/15 (swap 5 -> self-distilled adapter round 2): identical per task (3, 2, 3). Five
dev episodes per task do not separate versions whose held-out results differ (swap 5: carry_handback2 8/30 vs adapter 13/30 vs
round 3 18/30); held-out verification is the evidence for this session's changes. (Caveat: the swap-5 adapters were trained on
successes from dev eps 0-19, which include the panel episodes.)
## 01:20 VERIFIED ablation: dest_swap_kb_always (lever on from the first chunk, fixed dose) spatial_swap 2 held-out 0/30 vs
dest_swap_kb (gated on holding, feedback) 18/30: WHEN the internal lever acts decides between 0 and 60%.
## 01:20 VERIFIED ablation: dest_swap_kb_fixeddose (gated on holding, FIXED dose = tracked offset, no feedback) held-out 0/30 vs
18/30 with feedback: the adaptive dose (feedback on the lever input) is necessary. Because the 'always' variant also had a fixed
dose (the feedback branch only runs in the gated mode), WHEN was not isolated: added dest_swap_kb_alwaysfb.py (lever on from the
first chunk with the SAME feedback/release): dev eps 10-19 1/10 vs gated 4/10; VERIFY requested. One-shot adapters (k1a, k1b) and
round 4 (swap 5) also queued for verification.
Held-out 2x2 so far (spatial_swap 2, same tracking + lever): gated+feedback 18/30 | gated+fixed 0/30 | always+fixed 0/30 |
always+feedback pending.
## E67 (lab/e67_descent_flow_steps.py): WHETHER to descend is decided earlier than WHERE to go. Failed-hover chunks (29, lever on);
the prefix computed with the virtual-frame state (E60) swapped in only at a subset of flow steps; planned z in the executed 10 steps:
none +0.6 cm, all -6.1, first 5 -1.5 (31% of the change), last 5 -4.6 (78%), last 3 -3.5 (61%), last 1 -1.4 (30%).
Compare E64 (destination: first 5 steps 6%, last 5 94%): the phase/descent decision has a substantial early-flow component, the
destination almost none. Structure of the action expert's flow: a coarse 'what to do now' (phase) forms over the whole flow, the
'where exactly' is filled in at the end.
## 01:45 VERIFIED ONE-SHOT: kbdistil_swap2_one_k1a (adapter from ONE self-generated kb success, dev 5/10) spatial_swap 2 held-out
16/30 vs frozen 0/30 (PROMOTED, v083). (k1b, the better dev one, pending; both were sent to avoid cherry-picking.)
## E68 DATA SOURCE FOR DISTILLATION, same recipe (expert q/v rank 8, 300 steps), unseen eps 10-19:
  task      teacher data (successes in eps 0-9)                               adapter alone   teacher on eps 10-19
  swap 2    internal knob controller dest_swap_kb (6)                         9/10            kb 4/10
  swap 2    program-carry hybrid carry_handback4 (9; hybrid 9/10 on eps 0-9)  2/10            -
  swap 7    carry_handback4 (4)                                               4/10            ch4 7/10
  swap 7    carry_handback4 RELABELLED (tools/relabel_distill.py: carry chunks  0/10           -
            labelled by the VLA's own knob-steered chunk, hand-back states restored)
  swap 4    session-1 carry_handback2 data (7), expert-only (session 1 both: 1/10)  2/10        -
=> the clean same-task comparison (swap 2) confirms the claim: the VLA's own steered actions distil (9/10 from 6) where more and
better hybrid successes do not (2/10 from 9). Hybrid data are not useless (swap 7 4/10), and E57's loss gap (0.58 vs 1.07) is the
likely reason. My internal relabelling of hybrid carries failed (0/10): for the ~26 cm moves of swap 7 the knob-steered chunk
from the program's states is not a good label (outside the knob's closed-loop range, cf. kb on swap 7 0/5).
## 01:40 VERIFIED: kbdistil_swap2_one_k1b (ONE success, kb ep 3; dev 8/10) held-out 19/30 (v084); with k1a 16/30: one-shot
self-distillation from a single steered success gives 16-19/30 held-out on spatial_swap 2 (6 successes: 28/30; frozen 0/30).
VERIFIED round 4 swap 5 (kbdistil_r4_swap5, 29 successes, 500 steps): 15/30 (round 3 18/30, round 2 13/30): plateau ~15-18/30.
Held-out curve on spatial_swap 5 by number of self-generated successes: 10 -> 13/30, 20 -> 18/30, 29 -> 15/30.
## 01:45 VERIFY requested for swap_bank.py (retrieval-based reuse) on spatial_swap 2 AND on the TRAINED layout libero_spatial 2
(same instruction): held-out evidence that the bank helps on the swap and leaves the trained layout at frozen level.
## 01:55 VERIFIED: dest_swap_kb_alwaysfb (lever on from the first chunk, SAME feedback and release) held-out 0/30. Full held-out
2x2 on spatial_swap 2 (same tracking, same 8-knob lever; paper target 2):
                     feedback (adaptive dose)    fixed dose
  gated on holding   18/30 (dest_swap_kb)         0/30 (dest_swap_kb_fixeddose)
  always on          0/30 (dest_swap_kb_alwaysfb) 0/30 (dest_swap_kb_always)
WHEN the internal lever acts (only while holding: the shared planar code would otherwise move the reach, E41) and HOW STRONGLY
(dose corrected from the state) are both necessary; either ablation alone drops 18/30 to 0/30.
## 02:00 tools/curve.py -> notes/curve.md: HELD-OUT learning curve from INDEX.md (best promoted held-out result per task so far):
25 tasks verified since session 1; frozen total 119/750; library now 509/750 with 21 tasks above the frozen VLA (session 2 end:
see the v055 row; session 3 added swap 2 20->28, swap 5 8->18, + composition/one-shot rows).
## 02:10 ch4_adapter.py (carry_handback4 + the swap-4 self-distilled adapter attached): spatial_swap 4 eps 10-19 5/10 = carry_handback4
alone 5/10 (same eps): no gain from stacking the adapter on the hybrid (the hybrid's program carry and virtual frame already supply
what the adapter learned).
## 02:20 E69 MINIMAL SUFFICIENT ADAPTER (lab/e69_minimal_adapter.py; same 6 kb successes, same recipe, layer/target-restricted LoRA):
  config                    params   offline shift (E50)   sim unseen eps 10-19 (frozen 0/10)
  all layers q,v            322,560  0.65                  9/10 (kbdistil_swap2)
  all layers v only         107,520  0.69                  8/10
  all layers q only         215,040  0.61                  -
  odd (cross-attn) q,v      148,480  0.62                  -
  even (self-attn) q,v      174,080  0.70                  -
  layers 0,11,13,14 q,v      80,640  0.62                  8/10
  L11 q,v                    18,560  0.45                  7/10
  L11 v only                  5,120  0.29                  -
=> a 19k-parameter adapter on ONE layer - expert L11, the cross-attention layer that reads destination words (E23) - relearns the
new layout at 7/10; the full adapter spreads the correction (E62) but does not need to. VERIFY requested (kbdistil_swap2_L11.py).
Also 02:15: 'laundering' hybrid data through a student (swap 7 raw-hybrid adapter run on dev eps 0-9): 0/10 successes, nothing to
retrain on; dropped.
## 02:20 VERIFIED swap_bank.py (AdapterBank, retrieval from VLM-L2 agentview tokens; descend assist with an adapter):
  TRAINED layout libero_spatial 2 (same instruction): held-out 27/30 vs frozen 23/30 (p 0.15, not different: NO HARM - the
  bank leaves the frozen VLA untouched when the image says 'trained layout')
  spatial_swap 2: held-out 22/30 vs frozen 0/30 (PROMOTED, v088; the adapter alone, without retrieval/assist, 28/30)
=> retrieval-gated reuse is safe on the source layout and effective on the swapped one, decided from the network's own activations.
## 02:30 E63 IN CLOSED LOOP: dest_swap_kb_late.py = dest_swap_kb with the knob lever added only at the LAST 3 of the 10 flow steps:
spatial_swap 2 eps 10-19 7/10 vs 4/10 with the lever at every step (same eps). Restricting the intervention to where the plan is
set (E63/E64) loses nothing and may help (it leaves the early, instruction-independent prior alone). VERIFY requested (kb 18/30).
## 02:45 late-step lever on the other swap tasks (same eps 10-19 as the recorded kb runs): swap 5 5/10 (kb 5/10), swap 4 3/10 (1/10),
swap 0 1/10 (1/10); with swap 2 7/10 (4/10): 16/40 vs 11/40 overall, never worse. Restricting the internal lever to the last 3 flow
steps is a free improvement candidate (held-out pending on swap 2).
## 02:50 VERIFIED: kbdistil_swap2_L11 (LoRA on ONE expert layer, L11 q/v, 18,560 params; same 6 successes) spatial_swap 2 held-out
17/30 vs frozen 0/30 (PROMOTED, v090; full 322,560-param adapter 28/30). The destination-reading cross-attention layer alone
carries enough of the learned layout for 57% held-out success.
## 03:00 VERIFIED dest_swap_kb_late (lever at the last 3 flow steps only) spatial_swap 2 held-out 15/30 vs dest_swap_kb 18/30: the
dev difference (7/10 vs 4/10) was noise. Conclusion: restricting the lever to the last 3 flow steps keeps its effect (as E63
predicts: ~90%) but does not improve it. kb_late on swap 7 / 9 (eps 10-19): 0/10, 1/10 (large shifts stay out of reach).
## 03:10 E70 (lab/e70_minimal_rank.py): rank sweep of the minimal adapter (same 6 successes, offline fraction of the lever shift):
L11 q,v rank 1 (2,320 params) 0.09, rank 2 0.16, rank 4 0.31, rank 8 (18,560) 0.45 (sim 7/10, held-out 17/30); layers 0,11,13,14
rank 1 (10,080 params) 0.50. A rank-1 correction spread over 4 layers beats a rank-8 correction in one layer: the learned
destination needs a few independent directions per layer or a few layers, not one rank-one fact (contrast the lexical facts of
session 1, which were rank-one-ish at VLM L1). Not sim-tested.
## 02:30 PANEL v092: 41/80 (v071 40, v056 40, v033 35, frozen 5). notes/panel.md updated.

## 02:30 SESSION 3 STATE (read notes/SUMMARY.md session-3 block first; synthesis in knowledge/action_expert.md)
Verified this session (held-out, frozen 0/30): spatial_swap 2: kbdistil_swap2 28/30 (self-distilled adapter, 6 successes),
dest_swap_kb 18/30 (internal 8-knob controller), one-shot adapters 16/30 and 19/30, single-layer L11 adapter 17/30, swap_bank 22/30
(and 27/30 vs frozen 23/30 on the TRAINED layout: no harm); spatial_swap 5: round-3 adapter 18/30 (13/30 round 2, 15/30 round 4),
composition with the paraphrase 10/30; spatial_swap 4: adapter + descend 10/30 (round 3 10/30). Held-out ablations on swap 2:
gated+feedback 18/30 vs fixed dose 0/30, always on 0/30, always on + feedback 0/30; lever at the last 3 flow steps 15/30.
Held-out curve (notes/curve.md): frozen 119/750 -> 509/750 over 25 perturbed tasks.
Mechanisms: 8 closed-form action knobs at expert L0 (E42); success on contact -> descent gate with ~10 cm capture radius (E54,
E60, E61); the destination is read from the prefix by cross-attention, not in the MLP stream (E58), and set in the last ~5 of 10
flow steps by every route (E63, E64, E66); distillability = the teacher's actions are the VLA's own (E68: 9/10 vs 2/10 same task).
Nothing of mine is running. Registry (auto.py): spatial_swap 2 -> kbdistil_swap2_expert, 5 -> kbdistil_r3_swap5_expert.
## 02:45 E70 in sim: rank-1 adapter on expert layers 0, 11, 13, 14 (10,080 params; offline 0.50) spatial_swap 2 eps 10-19: 4/10
(L11 rank 8, 18.6k params: 7/10; full 323k: 9/10). PITFALL found on the way: a first run gave 0/10 because the loader used the
default alpha 16 (scale 16 for rank 1) while training used alpha = 2 x rank (scale 2): adapters with rank != 8 must store 'alpha'
in their json (adapter_min.py now reads it; E70 jsons patched). Size ladder (sim, unseen eps): 323k 9/10 > 108k (all v) 8/10 =
81k (4 layers r8) 8/10 > 19k (L11 r8) 7/10 > 10k (4 layers r1) 4/10.
## 03:00 E71 (lab/e71_closed_form_edit.py): CLOSED-FORM, TRAINING-FREE WEIGHT EDIT for the new layout (control view in weight space).
Minimum-norm dW of expert L11 self_attn.v_proj (320 x 320; in this cross-attention layer it maps the prefix's cached values, incl.
the instruction, into the expert) from the Jacobian of the chunk endpoint w.r.t. W on teacher (kb) observations, target = the lever's
shift. v1 (13 high holding obs, x/y only): |dW|/|W| 0.15, offline 1.01 (fit obs) / 0.98 (UNSEEN eps) of the lever shift, but SIM
0/10 (grasp fine, then x overshoot 4-8 cm and hover). v2 (49 obs: all holding chunks with the lever's x/y shift and zero z/grip
change + reach chunks with zero change): |dW|/|W| 0.63, offline 0.78 unseen; SIM spatial_swap 2 eps 10-19 2/10; + descend assist
(adapter_ra.py COMPOSITE=swap2_L11v_closedform_v2 ASSIST=descend PLANCHECK=0 RA_ADAPTER=none) 3/10 (frozen 0/10; trained L11 adapter
7/10, full 9/10). => a single closed-form matrix edit, no gradient training, moves the destination in closed loop, but the linear
fit on a few states does not match a trained adapter; offline 'fraction of the lever shift' is again an optimistic proxy (third
time: merged composite, rank-1 loader bug aside). Composites saved: library/composites/swap2_L11v_closedform{,_v2}.pt.
## 03:15 E71 follow-ups (spatial_swap 2, eps 10-19, frozen 0/10): 3 Gauss-Newton steps (residual 0.95 -> 0.17, offline unseen 0.93):
SIM 1/10, + descend 2/10. On-policy refit (E71b, lab/e71b_onpolicy_edit.py: teacher states + 136 states visited by the v2-edited
model, targets = frozen endpoint + lever shift; |dW| ~ |W|): + descend 3/10. The closed-form single-matrix edit plateaus at 2-3/10
whatever the fit (trained single-layer adapter 7/10, full 9/10): a linear, state-wise endpoint fit does not capture what the trained
adapter learns over whole trajectories (the descent and the approach). Line closed.
## 03:25 RETRIEVAL-GATE ABLATION (paper targets 2/3): the swap-2 adapter attached WITHOUT the bank's retrieval on the TRAINED layout
libero_spatial 2 (same instruction), eps 10-19: 0/10 vs frozen 10/10 (same eps, 10-step chunks). With retrieval (swap_bank.py) the
trained layout stayed at 27/30 held-out (frozen 23/30) while the swap got 22/30. A memorised-layout adapter is harmful outside its
layout; the internal-signal gate (VLM-L2 image tokens) is what makes reuse safe.
## 03:40 PHASE-SWITCHED ADAPTER (adapter_ra.py PHASE_GATE=1: LoRA B zero until holding, then on; + descend assist), eps 10-19:
spatial_swap 4 (kbdistil_all_swap4; in-sample eps for this adapter, same for both arms): phase-gated 2/10 vs always on 6/10;
spatial_swap 2 (kbdistil_swap2, unseen eps): 9/10 vs 9/10. Opposite of the knob lever (always on 0/30 vs gated 18/30 held-out):
the adapter learned a whole-trajectory behaviour (incl. the reach into the drawer on swap 4) and switching it on mid-task disrupts
it, whereas the lever is a pure destination shift that must be kept out of the reach. WHEN to intervene depends on what the
intervention encodes.
## 03:15 VERIFIED: closedform_swap2_descend (E71 training-free min-norm edit of expert L11 v_proj from 49 teacher observations, as a
composite, + descend assist) spatial_swap 2 held-out 7/30 vs frozen 0/30 (p 0.005, PROMOTED, v096). Ladder on spatial_swap 2
(held-out): closed-form one-matrix edit 7/30 < one-success adapter 16-19/30 ~ single-layer adapter 17/30 ~ internal controller
18/30 < full adapter from 6 successes 28/30.
## 03:20 E71c (lab/e71c_closed_form_task.py, TASK=5): the training-free closed-form edit of expert L11 v_proj on spatial_swap 5, fit
from only 3 teacher successes (eps 3, 6, 8; 18 observations incl. reach states with zero change; |dW|/|W| 0.56; offline 0.82 of the
lever shift on unseen eps) + descend assist: unseen eps 10-19 5/10 (frozen 0/10; trained adapter from 5 successes 4/10 dev).
VERIFY requested (closedform_swap5_descend.py).
## 03:22 VERIFIED: closedform_swap5_descend (training-free closed-form edit of ONE matrix from 3 teacher successes + descend) spatial_swap 5
held-out 10/30 vs frozen 0/30 (PROMOTED, v098; carry_handback2 8/30; trained adapters 13/30 (10 successes), 18/30 (20)).
Training-free closed-form layout edits: spatial_swap 2 7/30, spatial_swap 5 10/30 held-out.
## 03:25 END OF SESSION 3 WORK (driver deadline ~04:08). Nothing of mine running, no pending VERIFY files. Start the next session from
notes/SUMMARY.md (session-3 block) and knowledge/action_expert.md.

# SESSION 4 (2026-10-31 20:18-)
## 20:30 Layout map from first frames (tools: tracesum.py new; success end points of all saved dev successes): the plate stands at
three spots in the spatial_swap suite: A (raw agentview pixel ~(133, 70); swap 0, 2, 4, 5 AND 8), B (~(185, 128); swap 7, 9), and
elsewhere (1: front-right, 3: far right with the cabinet moved, 6: on the stove). Trained layouts: one spot T (~(195, 72)).
Success eef end points: swap 2/4 (0.09, 0.08), swap 0/5/8 (0.08, 0.00), swap 7/9 (-0.18, 0.25): contact succeeds anywhere the
held bowl overlaps the plate, the eef point depends on the grasp.
## E72 TRANSFER OF A LAYOUT ADAPTER TO A LAYOUT IT NEVER SAW: spatial_swap 8 (plate at spot A like swap 2; other instruction and
pick bowl). Eps 0-9, frozen 0/10:
  swap-2 adapter (kbdistil_swap2_expert) from the start 1/10; pooled multi4 adapter 1/10; swap-2 adapter + descend assist 2/10.
  Diagnosis (gripper qpos after the grasp; a held bowl keeps q ~0.002, a lost one falls to < 0.0012): frozen VLA loses the bowl
  in 0/10 (it keeps the grasp, then carries to the old plate spot); with the foreign adapter the bowl SLIPS DURING THE LIFT in
  9/10, 8/10, 7/10. The adapter (trained on swap-2's pick of another bowl) disturbs this pick's grasp-and-lift.
  PHASE-GATED (adapter_pg.py: adapter switched on only after the frozen VLA has held the bowl for 20 steps = lifted) + descend:
  eps 0-9 6/10, eps 10-19 7/10 (xs8_pg.py). VERIFIED held-out 22/30 vs frozen 1/30 (v101).
  => an adapter self-distilled on one layout is a reusable PLACE MEMORY for another layout with the same destination, once it is
  kept out of the pick (WHEN depends on what the entry encodes: session 3 found the opposite for an adapter on its own task).
  Same gated swap-2 adapter on the other spot-A layouts (eps 10-19): swap 2 8/10 (ungated own 9/10), swap 5 2/10, swap 4 0/10
  (drops when switched on during the drawer extraction, or descends 6-8 cm off), swap 0 1/10 (descends 4-8 cm beyond the plate).
## E73/E73b TASK-FREE PLATE-LOCATION RETRIEVAL (lab/e73b_place_keys_px.py; keys library/adapters/place_keys.npy): memory = a plate
pixel + the policy's own SigLIP patch features in a 3x3-patch disc there (from 2-3 source frames). Live score = cosine of the
disc features at each memory's pixel to its key. With memories at the gripper's success end points (E73) trained layouts were
confused with A (eef end points are not plate centres); with plate pixels read off the frames (E73b, T/A/B): 82/82 frames right
on all 10 trained layouts and swaps 0, 2, 4, 5, 7, 8, 9 (eps 2-7; keys from trained 0/2/5, swap 2/5/7 ep 0 only), margins 0.1-0.66;
on unknown spots (1, 3, 6) the best non-T score is <= 0.59 (true A/B >= 0.62-0.88) -> threshold 0.65 = 'no memory'.
E74 (negative): a linear 'plate' probe on single SigLIP patches with labels from one seed patch + region growing: labels hit
bowls/cookie box/table (as E33); localisation useless. Per-patch features do not isolate the plate; location-keyed memories do.
## E75 KNOWN vs NEW LAYOUT (lab/e75_layout_novelty.py): the swap_bank VLM-L2 un-pooled agentview key: own-layout cosine 0.75-0.86
(swap 2 0.745-0.80, 4 0.79-0.81, 5 0.82-0.86) vs new layouts with the same plate spot <= 0.73 (swap 8 0.70-0.75 to swap 2, swap 0
0.69-0.71) -> threshold 0.76.
## 21:50 place_bank.py = ONE GENERAL ENTRY (no task id): plate spot (E73b) -> T: frozen; A/B: known layout (E75) -> its own adapter
(whole trajectory) + descend, else the spot's place-memory adapter phase-gated (E72) + descend. Dev eps 10-19, every retrieval
decision correct (logged): swap 8 (new) 6/10, swap 2 8/10 (known), swap 5 4/10 (known, r3 adapter), swap 4 4/10 (known),
swap 0 0/10 (new: place memory overshoots), TRAINED spatial 8 9/10 (T -> untouched). VERIFY requested: swap 8, swap 4, trained 8.
## 21:30 VERIFIED (held-out, frozen in brackets): place_bank swap 8 23/30 (1/30; layout never used for any entry), swap 4 13/30
(0/30; previous best 11/30 carry_handback2, 10/30 adapters), TRAINED spatial 8 25/30 (16/30: the bank chose 'no intervention'
in every episode; the gain is the 10-step re-planning of the program vs the frozen default, not an adapter -> 'no harm').
## 21:40 place_bank2.py = place_bank + E76 PLATE SEARCH + FEEDBACK LEVER on the place-memory path. E76 (lab/e76_plate_search.py):
sliding the mean plate key over all 3x3-patch discs finds the plate on trained layouts (4-12 px), spot-A layouts (2-15 px) and,
visually, swap 1 and swap 3 (new spots); it misses the far spot B (28-56 px) and the plate on the stove (swap 6). The plate pixel
backprojected at z 0.95 approximates the gripper's success point (A: (0.092, 0.014) vs measured (0.08, 0.00); swap 1: (0.147, -0.068)
vs its one success (0.162, -0.047)). After the transport the 8-knob lever integrates 0.5 x (goal - hand) and the gripper knob
releases when the hand settles within 3 cm. Dev eps 10-19: swap 0 0/10 -> 5/10, swap 8 6/10 -> 7/10; on the KNOWN-layout path the
lever hurts (swap 4 4/10 -> 1/10: that grasp holds the bowl ~7 cm off-centre, so the eef goal is wrong) -> lever only on the
place-memory / new-spot paths; swap 2 7/10, swap 5 4/10 unchanged. VERIFY requested on swap 0.
## 21:45 SPOT B (swaps 7/9) with the lever toward the memory goal (xb_lever.py): the lever SATURATES: commanded -30 cm moves the
hand ~-18 cm, 4-9 cm short (swap 7 0/10, swap 9 1/10). Swap-7 adapters (rawhybrid, vdistil) phase-gated on swap 9: 0/10 (they carry
to the trained spot). CHAINED CURRICULUM (tools/train_chain.py: adapter from 9 UNSUCCESSFUL lever-steered carries cut where the
bowl came closest to the goal, 173 chunks; round 2 = that adapter phase-gated + lever, xb_chain1.py): the held bowl now reaches
the B region (e.g. (-0.21, 0.275), (-0.23, 0.248)) but 0/10 contacts; final frames: the bowl hangs beside the plate (the plate sits
behind the arm and may be pushed). Parked; swaps 7/9 keep carry_handback4 (17-18/30).
## 21:55 swaps 1 and 3 with place_bank3 (= v2 + true-hold criterion q > 0.0015; v1/v2 counted a grasp closed on nothing (q ~0.0007)
as holding and switched the memory on) and the nearest-memory start: both fail at the PICK: swap 1 the frozen VLA's own grasp of
this bowl slips during its lift in 8/10 (trained layout baseline only 5/10), swap 3 (bowl on the moved cookie box) rarely grasps.
The place half works (ep 7: held bowl at (0.163, -0.105) near the searched goal). Pick retargeting needed (session-3 reach knobs).
## E77 WHY A FOREIGN ADAPTER MAKES THE BOWL SLIP (lab/e77_lift_slip.py; frozen10.py recordings of swap 8 with 10-step re-planning,
8 eps, chunks right after the grasp; predicted chunk without -> with the swap-2 adapter):
  swap 8 (foreign):  chunk+1 planned 50-step height z +5.1 -> -5.2 cm, chunk+2 +2.7 -> -11.0, chunk+3 +1.1 -> -9.3; executed 10-step
                     lift z10 unchanged (+5.4 -> +5.2); lateral y10 -5.8 -> -7.0 (faster sideways).
  swap 2 (own data): chunk+0 z +3.5 -> +7.5, chunk+1 -1.0 -> +3.7 (the adapter RAISES the carry there).
=> the self-distilled adapter carries a layout-specific CARRY-HEIGHT plan, not only a destination: on another pick it plans a
carry 10-14 cm lower and pulls sideways right after the grasp, so the bowl is dragged and slips. Phase gating (switch on after the
lift) removes exactly this part. Cause of 'grasp-keeping breaks far from memory' for adapters: the lift is part of a memorised
trajectory (state -> height plan), not an independent skill.
## 21:50 VERIFIED place_bank2 spatial_swap 0: held-out 9/30 vs frozen 0/30 (v106; previous best carry_handback4 8/30, program carry).
## 22:00 ONE ROUND OF LEARNING FROM USE (place_bank4.py, E78 keys bank_keys_v2.pt): place_bank2 run on its two new layouts (dev eps
0-9, --save-obs): swap 8 6/10, swap 0 2/10; adapters distilled from those successes (pb_swap8: 6 eps / 83 chunks; pb_swap0: 2 / 30)
and the layouts added as KNOWN. Eps 10-19: swap 8 7/10 (= v2 7/10), swap 0 0/10 (v2 5/10); own adapter on the gated+lever path
(pb4_sg.py) 6/10 and 0/10. => no gain from one round with few successes (2 successes are too few on swap 0, as E51); the general
place-memory path stays the entry for these layouts.
## 22:10 auto.py v2 (retrieval instead of the task-id registry; old = auto_v1_registry.py): *_swap -> place_bank2 decides from the
first frame; no adapter -> carry_handback4 fallback. E79: the plate keys alone fire on 5/62 goal-suite frames -> E79b SCENE GATE in
place_bank2 (max VLM-L2 layout-key cosine to the stored spatial layouts: goal scenes <= 0.61, spatial layouts the bank serves
>= 0.64; gate 0.62). Checked: swap 8 -> place memory, swap 7 / swap 3 / goal_swap 9 -> fallback. PANEL (dev eps 0-4) s4_auto2
42/80 (v092 41, frozen 5); panel2 (swap 4/5/9) 1/2/3 of 5.
## 22:20 E80 (lab/e80_natural_place.py): the frozen plan's 50-step endpoint reaches the actual place point only ~40-50 steps after
the grasp, and on swap 8 the frozen place point is already pulled by the image -> no reliable 'bowl-in-hand offset' from the
frozen plan. (Motivation: on swap 2/4 the plate-centre goal is wrong by the grasp offset, ~6-7 cm.)
## 22:25 Training-free pipeline (cf_pg.py / cf_lever_swap2.py: E71 closed-form edit, phase-gated, + plate-search lever + descend):
swap 2 (own layout) gated 2/10 = ungated 2/10 (no slips with the edit; it lands 3-5 cm past the plate), + lever 1/10; transfer to
swap 8 2/10, swap 0 2/10 (adapter place memory 7/10, 5/10). The closed-form edit transfers weakly.
## E81 LEVER SATURATION IS NOT IN THE INTERFACE (lab/e81_lever_saturation.py): offline, the E42 x/y knobs move the planned 50-step
endpoint linearly up to +-40 cm (commanded -30 -> -31.3 cm) on holding obs. E81b (lab/e81b_stall_states.py) at the STALLED
states of the spot-B lever runs (hand 5-9 cm short): with the knob at -30 cm the plan ENDS 17 cm past the goal, yet the first 10
steps of the plan (the only ones executed) move -0.3 cm (natural: +6 cm back toward the memorised place point). => beyond the
capture radius the near-term part of every plan is a pull back toward memory; an endpoint lever moves the end of the plan, not
its beginning; the hand stalls where the two balance. Fix = executed-motion knobs (E49).
## 22:45 STALL BREAKER (place_bank5.py; xb_early.py on spot B: no adapter): endpoint lever + executed-motion x10/y10 knobs
(0.7 x error, <= 4 cm/chunk) when progress toward the goal < 1.5 cm/chunk + executed-motion descent z10 -4 cm when over the goal
(the descent gate is shut there, E61). Swap 7 dev 3/10, 3/10, 1/10, 0/10 across runs (high variance), swap 9 2/10, 0/10, 2/10;
VERIFIED swap 7 held-out 1/30 (not promoted): the adapter-free internal controller is not enough.
SELF-DISTILLED SPOT-B PLACE MEMORY (session-3 recipe on a new teacher): pmB1 from 3 xb_early successes (1 swap 7, 2 swap 9) ->
xb_pm.py (place_bank5 + pmB1 phase-gated): swap 7 eps 10-19 4/10 (clean) and 3/10 on 0-9; swap 9 eps 0-9 1/10 (clean), 10-19 5/10
and 3/10 (in-sample eps). ROUND 2: pmB2 from 13 successes (3 teacher + 10 student) -> xb_pm2.py: swap 7 7/10, swap 9 5/10 (dev
eps 0-9, partly in-sample). VERIFY requested on swaps 7 and 9 (hybrid carry_handback4: 18/30, 17/30; frozen 0/30).
## 23:05 E82 WHY THE VLA'S OWN GRASP FAILS ON spatial_swap 1 (frozen10 recordings, eps 0-9; lab/e82_reach_drift.py): trained
spatial 1: 9/10, bowl held ~50 steps, lifted 16-18 cm; swap 1: 0/10, the gripper closes on AIR in 10/10 (q < 0.0015 within 5-10
steps, no lift). The pick bowl did not move, but the reach stops short: gripper-closing point x -0.104 vs -0.182 (trained), z +2 cm.
The planned grasp point (lowest point of each plan) is biased ~+3-4 cm in x from the first chunk and drifts a further ~5 cm as the
hand approaches. => second mechanism of 'grasp breaks far from memory': objects moved ELSEWHERE in the scene pull the reach off an
object that did not move (image-driven reach bias that grows near the target, presumably through the wrist view). Not fixed.
## 23:10 COMPOSITION OF TWO GENERAL ENTRIES (compose_lan_bank.py; paraphrase of spatial_lan 8 'pick the bowl beside the plate and put
it on plate' on the spatial_swap 8 layout: neither the layout nor the pairing was used by any entry), eps 10-19: paraphrase only
0/10, canon rewrite only 0/10, canon + place_bank2 7/10 (= bank with the original wording 7/10; the rewrite recovers the trained
wording exactly). VERIFY requested.
## 23:10 VERIFIED xb_pm2 spatial_swap 7: held-out 19/30 vs frozen 0/30 (v113, PROMOTED; carry_handback4 hybrid 18/30). FIRST
internal solution beyond the capture radius at spot B (~26 cm from the memorised place point): adapter-free stall-breaker
controller (held-out 1/30 alone) -> 3 successes -> student pmB1 -> +10 own successes -> pmB2 (13), phase-gated, + lever + stall
breaker. As in session 3 (E50), the self-distilled student far exceeds its internal teacher (19/30 vs 1/30).
## 23:45 VERIFIED: xb_pm2 swap 9 9/30 (v114); compose_lan_bank swap 8 (paraphrase x layout never used; canon + place_bank2) 12/30 vs
frozen 1/30 (v116, PROMOTED; the bank with the original wording 23/30 (v1)); place_bank5 (E83 scene gate over all known layouts,
spot-B memory pmB2, stall breaker only for goals > 20 cm from the trained spot) swap 9 16/30 (v117; hybrid 17/30).
auto.py now dispatches swaps to place_bank5 (fallback carry_handback4). steerlib/placemem.py packages the retrieval functions.
## 23:45 ROUND 3 FROM USE: v5 dev eps 0-19 (--save-obs): swap 7 13/20, swap 9 13/20, swap 8 11/20, swap 0 7/20. pmB3 (39 B successes,
600 steps), pmA1 (18 successes of swaps 0 + 8 = the two layouts no adapter was trained on; 500 steps) -> pb5_r3.py: swap 0 6/20,
swap 9 11/20 (in-sample, = v5). VERIFY requested on swaps 0 and 9 (dev does not separate versions).
## 00:00 goal_lan 3 (open_knob_place.py + OUT = -0.04 / -0.07 deeper into the drawer, okp_out04/07.py), eps 0-4: 0/5, 0/5; the
VLA's carry now releases early, 8-10 cm short of the target (release at t 222-265). Line closed again for this session.
## 00:00 HELD-OUT TABLE for the ONE general entry (place_bank5 = auto.py's swap path) requested: swaps 0, 2, 4, 5, 7, 8 (+ 9 done:
16/30) and TRAINED spatial 4 and 7 (no-harm checks; spatial 4 shares its instruction with a known swap adapter).
## 00:10 swap 6 (plate moved onto the stove): frozen10 eps 0-5: the VLA grasps ~6 cm off its trained pick point and loses the bowl
within 25-80 steps in 5/6 -> another pick problem (as swaps 1, 3), not a place problem. Parked.
## E84 SOURCE OF THE REACH BIAS (lab/e84_reach_bias_source.py, swap 1 frozen10, planned grasp point = lowest point of the plan):
chunks 0-2: real images (-0.133, 0.261), agentview replaced by the trained layout's frame (-0.159, 0.271), wrist replaced (-0.136),
both (-0.161) (trained layout's own plan ~(-0.168)): the SCENE camera starts the bias. Last 4 chunks before the grasp: real
(-0.095, 0.329), trained agentview (-0.107), trained wrist (-0.075), both (-0.067) (trained grasp -0.188): near the object the bias
is carried by the off-course hand STATE, images no longer correct it. => reach errors on these layouts are a small image-driven
bias at the start that the policy then commits to through its own state (self-reinforcing), not a late perceptual pull.
## 00:15 ablation VERIFYs requested (paper target 2): xs8_s2ad_desc (place memory UNGATED + descend) on swap 8 vs xs8_pg 22/30;
place_bank (no lever) on swap 0 vs place_bank2 9/30.
## E85 TRAINING-FREE IMITATION EDIT (lab/e85_closed_form_imitation.py): closed-form min-norm edit of expert L11 v_proj fitted so the
frozen VLA's predicted chunk reproduces what a teacher EXECUTED (x10, y10, z10 + 50-step x, y) on the holding chunks of 3 successes
of the adapter-free spot-B controller (reach chunks: no change). 1 GN step (LAM 1e-3): |dW|/|W| 1.46, linearisation overshoots;
3 GN steps (LAM 3e-2): training residual x10 2.40 -> 0.51 cm, x50 9.81 -> 0.62 cm, |dW|/|W| 0.96 (composite B_cf_imit). In the bank as
the spot-B place memory (xb_cf.py, place_bank5 with PLACE_B=cf:...; composites now apply through the LoRA-wrapped weights):
swap 7 1/10, swap 9 0/10 (eps 0-9; adapter pmB1 from the same 3 successes 3/10, 1/10): holds, reaches the B region, does not come
down. The closed-form one-matrix edit stays well below a trained adapter even when fit to executed motion.
## 00:50 VERIFIED round 3 (pb5_r3: pmA1 from 18 bank successes on swaps 0+8, pmB3 from 39 B successes): swap 9 19/30 (best: v5 with
pmB2 16/30, xb_pm2 9/30, hybrid 17/30), swap 0 7/30 (v2 with the swap-2 memory 9/30). Spot-B memory improves with rounds of own
data (3 -> 13 -> 39 successes: swap 9 held-out 9 -> 16 -> 19/30); the pooled spot-A memory does not beat the transferred swap-2 one.
## 00:55 goal_swap 8 ('put the bowl on the plate'; plate moved ~21 cm from the trained place point, bowl moved 4-13 cm). E76 plate
search FINDS the plate in goal scenes (trained goal 8, goal_swap 8/1/2: right on all frames checked) -> gs_lever.py (place_bank5
NOMEM: no stored memory, lever + stall breaker toward the searched plate; LEVER_EARLY: lever from the lift + gripper knob +1 keeps
the grasp closed until 5 cm from the goal, because the memorised place point opens the release gate). Without LEVER_EARLY 0/20
(the VLA releases at the OLD plate spot before the lever engages); with it 1/20: the hand now reaches the found plate (errors
<= 2-4 cm), but the GRASP is marginal (gripper q 0.0016 -> 0.0009 within 10 steps: the VLA catches the moved bowl's edge).
goal_swap 8 = pick retargeting (session-3 reach knobs need the tracked pick offset) + place beyond the capture radius. Parked.
## (clock correction: entries stamped 00:50/00:55 above were written at ~00:10-00:15; earlier ones since 23:45 drift similarly)
## 00:30 place_bank6.py = v5 + LEVER ON THE KNOWN-LAYOUT PATH toward that layout's STORED SUCCESS POINT (mean gripper end point of its
dev successes: swap 2 (0.094, 0.081) n=28, swap 4 (0.080, 0.091) n=22, swap 5 (0.079, -0.010) n=40; it contains the grasp offset of
that pick, which the plate-centre goal lacked: swap 4 4/10 -> 1/10 in v2). Dev: swap 4 eps 10-19 7/10 (v1 path 4/10), eps 0-9 6/10
vs v5 4/10 (paired); swap 5 eps 10-19 5/10 (v1 4/10). VERIFY requested on swaps 4 and 5.
## 00:35 VERIFIED no-harm of the general entry on TRAINED layouts: place_bank5 libero_spatial 4 19/30 (frozen 12/30), spatial 7
26/30 (25/30).
## 00:40 PICK FIX BY A COUNTERFACTUAL SCENE (cf_reach.py; from E84): for the first CF_K reach chunks the policy sees the agentview
frame of a TRAINED layout at the same chunk index (library/references/reach_frames.npz: frozen10 recordings of trained spatial
0-9, ep 0) instead of the real one; wrist image and state stay real. spatial_swap 1, eps 0-9, bowl HELD > 100 steps:
frozen 0/10 (closes on air) | trained frame retrieved by scene key (E83 keys, trained only) K=3 2/10, K=6 2/10 (retrieval picked
trained 0/8/1: the key does not identify the layout of the same instruction) | trained frame of the layout trained with the SAME
instruction (BY_INSTR: exact match in the trained instruction list) K=3 6/10, K=6 10/10, grasp point x -0.18 = trained grasp.
=> a few chunks of the remembered scene cancel the early reach bias, and the self-reinforcing state does the rest correctly.
pick_place.py (cf_reach K=6 + place_bank5: new spot, nearest memory A + lever + stall breaker): swap 1 3/20 (frozen 0): the bowl
reaches the plate region but hovers 3-5 cm off and ~4 cm high.
E86 GROWING THE MEMORY STORE (lab/e86_add_memory_c.py): spot C = swap 1's plate pixel (search) with a plain key fires on every
layout (0.82-0.93: the disc there is mostly table); CONTRASTIVE key (minus the mean feature at that pixel over trained layouts):
swap 1 0.53-0.73 vs every other layout <= 0.31 (place_keys_v2.npy). place_bank7.py (= v6 + contrastive memories, C -> pmC1 from 2
successes) in pick_place7.py: 4/20; round 2 (pmC2, 3 successes) 2/20. Too few successes to bootstrap (cf. spot B started from
a 3-success teacher but its successes came faster). VERIFY requested for pick_place7 on swap 1.
## 01:05 VERIFIED: place_bank (v1, NO lever) swap 0 0/30 vs place_bank2 (lever toward the found plate) 9/30 and place_bank5 8/30:
held-out ablation of the feedback lever on a new layout. place_bank5 swap 2 22/30 (the swap-2 adapter alone 28/30, swap_bank 22/30:
the descend assist of the bank costs on its own layout?).
## 01:10 cf_reach (BY_INSTR, K=6) on the other pick failures, eps 0-9, held > 100 steps: swap 6 4/10 (frozen ~1/6; grasp point moves
toward the trained one), swap 3 0/10 (its bowl really moved with the cookie box: the remembered scene sends the hand to the old spot).
## 01:20 DOWN_R (radius of the executed-motion descent) 3 -> 5 cm (plate contact anywhere counts): swap 1 pick_place7 6/20 (vs 4/20,
2/20, 3/20 for the variants above; VERIFY switched to pick_place7d), swap 7 bank 8/10 vs 7/10 (no harm).
## 01:30 place_bank8.py = CONSOLIDATED GENERAL SWAP ENTRY (auto.py now dispatches swaps to it): v7 + DOWN_R 5 cm + pmB3 + the
counterfactual reach REPLAYED ONLY for memories learned with it (spot C). With the reach fix on every layout swap 8 fell to 3/10 and
5/10 (vs 7/10 without, pb8_nocf): the VLA's own grasp was fine there and the remembered scene costs. Dev eps 10-19: swap 2 9/10,
swap 4 9/10, swap 9 5/10, swap 8 6/10, swap 1 4/10. VERIFY requested on swaps 1, 0, 8.
## E87 THE PLACE MEMORY IS (MOSTLY) LANGUAGE-FREE ONCE HOLDING (lab/e87_memory_language.py; frozen10 swap-8 recordings; swap-2
memory on - off, predicted 50-step endpoint, mean |shift|): HOLDING chunks (30 obs): own instruction (task 8) 10.2 cm, the adapter's
training instruction (task 2) 12.1, EMPTY instruction 11.2, another spatial instruction (task 5) 6.3, a goal-suite instruction 7.0.
REACH chunks: 3.4-4.7 cm under every instruction. => after the grasp the memory is read from image + state (an empty instruction
gives ~the full shift); an explicit other instruction partly competes with it (its own destination plan, cf. E52 'halved'). This is
why one layout's memory transfers to another task's instruction (E72) once it is switched on after the lift.
## 01:50 swap 6 teacher (s6_teacher.py: plate on the stove, goal-only memory D read off a dev frame (pixel (92, 142) -> (-0.204,
-0.124) at z 0.98, ~42 cm from the trained spot), counterfactual reach + lever + stall breaker): 0/20. Grasps now hold in most eps;
the hand reaches the goal's x but stays 20-35 cm short in y. ~40 cm is beyond what the stall breaker covers (spot B ~26 cm works).
## E88 THE NEAR-TERM PULL IS ANCHORED ON PROPRIOCEPTION (lab/e88_pull_source.py; 11 stalled spot-B states of xb_lever swap 7, endpoint
knob x -30 cm on; executed 10-step motion): real inputs dx -0.3 cm; proprio eef shifted to the memorised place point (trained
spatial 7 reference) -7.1 cm; shifted halfway -4.3 cm; scene image replaced by the trained layout's late frame +0.1 cm (no help);
planned descent ~-8 to -9 cm in all. => the first steps of each plan go from where the policy BELIEVES the hand is back toward its
memorised place point; the image does not anchor it. This unifies E61 (descent gate opens near the memorised point in proprio
space), E81b (the endpoint lever cannot overcome the near-term pull) and why the hybrids' virtual frame (state shift) works at the
hand-back: beyond the capture radius the controlling variable is the proprio state relative to memory. (Not closed-loop tested as a
lever: needs the memorised place point, i.e. a reference; the executed-motion knobs reach the same effect without it.)
## 01:55 E88 in closed loop (xb_proprio.py, mechanism check with the twin reference; spot B, no adapter, endpoint lever + proprio
shift FRAC x (memorised place - hand) from the lift until 5 cm from the goal): FRAC 0.5 0/10, 1.0 0/10. The shift moves the hand but
ALSO opens the descent gate at once (E61: the policy believes it is near its place point): the bowl is lowered to table height
mid-transport (z 0.92) and dragged, overshooting in y. Proprio is the anchor of both the pull and the descent decision, so it cannot
be used to remove one without the other; the executed-motion knobs act on the motion alone.
## 02:00 VERIFIED place_bank5 swap 8 13/30 (v1 place_bank 23/30, xs8_pg 22/30; compose_lan_bank (v2-based) 12/30): the plate-search
lever HURTS where the transferred memory already lands (~3 cm from the plate-centre goal) while it HELPS where it overshoots
(swap 0: 0 -> 9/30). place_bank9.py = v8 + 5 cm DEADBAND on the lever, no release lever: dev swap 8 9/20, swap 0 8/20 (v5 11/20,
7/20). VERIFY requested on swaps 8 and 0 (with v8's pending runs: v1 / v5 / v8 / v9 on the same held-out states).
## 02:05 VERIFIED GATING ABLATION (paper target 2): swap-2 place memory on swap 8 attached from the start (+ descend) held-out 4/30
(n.s. vs frozen 1/30) vs switched on after the lift (xs8_pg) 22/30. WHEN the reused memory acts decides between 13% and 73%.
## 02:15 COMPOSITION AT SPOT B (compose_lan_bank8.py: canon_v16 + place_bank8; spatial_lan 7 paraphrase 'lift bowl from stove and set on
plate' on the spatial_swap 7 layout, a pairing never used): dev eps 0-9 6/10, 10-19 6/10 (canon recovers the trained wording; the
bank retrieves spot B -> pmB3 + lever + stall breaker). VERIFY requested.
## 02:15 queue trimmed: place_bank6 (swaps 4/5) and pick_place7d (swap 1) requests removed (contained in place_bank8); place_bank8 swaps 5, 7 added.
## 02:30 WHEN dose-response of the place-memory gate (xs8_pg_h10/h35.py, swap 8 dev eps 0-19): switched on after 10 held steps 12/20,
20 steps 13/20 (xs8_pg), 35 steps 13/20; from the start 1-2/10 dev, 4/30 held-out. Any time after the grasp is established works;
before it (during the grasp and the first lift) it fails.
## 02:35 VERIFIED: place_bank8 swap 0 11/30 (best for swap 0; v2 9, v5 8), swap 1 5/30 (p 0.026, PROMOTED: FIRST held-out result on
swap 1, via the counterfactual-scene reach + learned spot C), swap 2 26/30 (v5 22/30; known-layout lever toward the stored success
point); place_bank9 (5 cm lever deadband) swap 0 4/30: the small lever corrections matter on swap 0.
## 02:45 VERIFIED: place_bank8 swap 4 19/30 (best ever; v1 13/30, v5 11/30: the known-layout lever toward the stored success point), swap 5 15/30 (r3 adapter alone 18/30, v5 16/30).
## 02:55 VERIFIED compose_lan_bank8 (spatial_lan 7 paraphrase x spatial_swap 7 layout, canon + place_bank8) 13/30 vs frozen 0/30.
## 03:08 VERIFIED place_bank8 swap 9 19/30. ONE general entry (place_bank8, auto.py): swaps 0 11, 1 5, 2 26, 4 19, 5 15, 7 18, 8 16, 9 19 = 129/240 held-out (frozen ~1/240).
## 03:15 SWAP-8 REGRESSION (v1 23/30 -> v8 16/30 held-out): paired dev eps 0-19 v1 13/20, v8 11/20; of the 10 episodes where they
differ, v8's failures had the RELEASE LEVER fire in 4 (ep 0 ends at v1's success position, gripper opened: LIBERO counts contact
with the gripper closed, E54) and drifted/hovered otherwise. place_bank10.py = v8 without the release lever (REL_DOSE 0): dev swap 8
12/20, swap 0 6/20 (n.s.). VERIFY requested on swaps 8 and 0.
## 03:30 VERIFIED place_bank10 (v8 without the release lever): swap 0 10/30 (v8 11), swap 8 10/30 (v8 16). The release lever is NOT
the cause of the swap-8 regression. Held-out on swap 8 across versions: WITHOUT the plate-search lever on the place-memory path
22/30 (xs8_pg), 23/30 (place_bank v1); WITH it 12 (compose, v2), 13 (v5), 16 (v8), 9 (v9 deadband), 10 (v10). On swap 0 the lever is
needed (0/30 without, 8-11/30 with). OPEN: a state-based rule deciding when the found-plate lever should act (e.g. only if the hand
stalls > X cm from the goal after the memory's own descent attempt), then one entry for both. auto.py stays on place_bank8.
## 03:38 place_bank11 (found-plate lever only after the memory's own placing attempt stalled): dev swap 8 13/20 (= v1), swap 0 1/20
(= v1: on swap 0 the memory overshoots WITHOUT stalling, so the lever never engages). Not a fix; not verified. A discriminating
signal must tell 'landing on the plate' from 'overshooting' - candidates: the wrist view at the descent (plate under the bowl?) or
the distance between the memory's planned end point and the found plate before the descent.

## 03:40 END OF SESSION 4 STATE (read notes/SUMMARY.md session-4 block first; synthesis in knowledge/place_memory.md; ledger
discoveries.md #38-50; recipe knowledge/recipes.md 'Swapped layouts, session 4').
- Entry: auto.py v2 -> *_swap: place_bank8.py (no task-id adapter registry; retrieval from the policy's own activations), held-out
  129/240 over spatial swaps 0, 1, 2, 4, 5, 7, 8, 9 (frozen ~1/240); *_lan: canon_v16 unchanged.
- Best per task (held-out /30): swap 0 11 (v8), 1 5 (v8), 2 28 (session-3 adapter), 4 19 (v8), 5 18 (r3 adapter), 7 19 (xb_pm2),
  8 23 (place_bank v1), 9 19 (v8, pb5_r3). Held-out curve 551/810 over 27 tasks (frozen 120/810).
- Mechanisms: E72/E77/E87 place memories (phase gating, carry-height plan, language-free once holding); E81/E81b/E88 the pull to
  memory is in the executed steps and anchored on proprio; E82/E84 reach bias started by the scene image and committed via state.
- Nothing of mine is running; no VERIFY files pending.
## 03:40 PANEL s4_v8 (auto.py -> place_bank8, dev eps 0-4): 42/80 (s4_auto2 42, v092 41, frozen 5); spatial_swap 1 2/5 (first non-zero on the panel); panel2 swap 4/5/9: 2/2/4 of 5 (v080 3/2/3).
## E89 (lab/e89_lever_need.py; place_bank5 recordings, swap-2 memory attached, holding chunks before the descent): distance of the
memory's planned 50-step end point to the found plate goal (min / median over 4 chunks): swap 8 (memory lands, lever hurts)
2.4-10.8 / 6.8-11.8 cm, successes at 6-11 cm; swap 0 (memory overshoots, lever needed) 1.2-6.8 / 3.2-14 cm. => on swap 8 the
memory's correct placement is ~7 cm from the plate CENTRE in gripper coordinates (this grasp holds the bowl off-centre), so the
plate-centre eef goal drags a correct placement off; on swap 0 the plan is close but the executed carry overshoots. The planned-end
distance is not the switch; the gripper goal needs the bowl-in-hand offset (cf. E80, place_bank6's stored success points). Next:
estimate the offset from the wrist view or from the grasp (eef vs pick-object position at the grasp).

# SESSION 5: META-LEARNING ON NEW TASKS (library/adapt.py)
## 2026-11-08 start. adapt.py was the seed (returns "none"); outputs/adapt/RESULTS.md empty.
## E90 FROZEN ON NEW TASKS (2 eps each, traces + obs in outputs/programs/none/<suite>__<task>): goal_task 0/1/4/9, spatial_task 0,
object_task 1, 10_task 1/2, libero_90 7/20/35/47/73: 0/26. The VLA runs a memorised skill of the scene (grasps the trained object).
## E91 GOAL CONTAINMENT (SUPERSET SKILLS) (library/programs/probes/instr.py, 3 eps each, eps 0-2): run a TRAINED instruction of the
same scene whose goal contains the new goal; LIBERO checks the goal every step, so the episode succeeds as soon as the
trained composite passes through the new goal state:
  libero_90 19 'put the moka pot on the stove'  <- 'turn on the stove and put the moka pot on it' (libero_10 2)   2/3 (frozen 0/10)
  libero_90 20 'turn on the stove'               <- same                                                           3/3 (0/10)
  libero_90 47 'cream cheese box in the basket'  <- 'put both the alphabet soup and the cream cheese box in the basket' 2/3 (0/10)
  libero_90 72 'white mug on the plate'          <- libero_10 6                                                    2/3 (0.1)
  libero_90 70 'pudding to the right of the plate' <- libero_10 6                                                  3/3 (0/10)
  libero_90 33 'close the microwave'             <- libero_10 9 (mug in microwave and close it)                    3/3 (0/10)
  10_task 8 'put the left moka pot on the stove' <- 'put both moka pots on the stove'                             2/3 (0.3)
  10_task 1 'alphabet soup and butter in basket' <- SEQUENCE libero_10 0 || libero_10 1 (switch on release)       2/3 (0/10)
=> many 'new' tasks are sub-goals of trained long-horizon skills: retrieval by goal containment + skill sequencing gives first
successes with no learning at all. Mechanism: the success predicate fires mid-composite.
## E92 SCENE KEYS (steerlib/skills.py scene_key: 24x24 RGB of the first agentview frame, mean-centred; trained index from
library/tools/first_frames.py, 40 trained tasks x 3 initial states -> skills/trained_first_frames.npz): meta-train frames in
trained scenes match their scene at 0.95-0.99 (libero_90 KS3 -> libero_10 2 0.99, KS4 -> 10:3 0.97, KS6 -> 10:9 0.98, LR1 -> 10:7
0.97, LR6 -> 10:6 0.97, STUDY1 -> 10:5 0.98, goal/spatial/object/10 *_task -> their trained scene 0.96-0.99); unseen scenes
<= 0.82 (KS1 0.74, KS10 0.75, KS7 0.73, KS9 0.66, LR3 0.82, LR4 0.80, STUDY3 0.90 (STUDY1-like), STUDY4 0.62). Threshold 0.93.
## adapt.py v1 = scene key from episode 0 -> candidates (skills.candidates: in-scene trained skills ranked by weighted goal-word
coverage, pairs as sequences (steerlib/seqprog.py), experience store, original) -> successive halving with MULTIPLEXED runs
(one simulator process screens several candidates: episode i -> plan i mod n) 5x2, 2x3, best x3 -> best plan as program;
result appended to library/skills/experience.jsonl (same task excluded at retrieval). Run s5_v1 on 14 meta-train tasks.
## s5_v1 libero_90 19 ('put the moka pot on the stove'): adapt chose the libero_10 2 composite (15/16 on dev), HELD-OUT 10/10 vs
frozen10 1/10 (20 episodes spent, 11.9 min incl. held-out eval).
## E93 OBJECT NOUN vs MEMORISED REACH (lab/e93_object_grounding.py; frozen object_task 1 episode 0, layout of trained object 1 =
cream cheese; predicted 50-step endpoint for 'pick up the <obj> and place it in the basket', 10 objects): chunk 0 endpoint spread
2.0/2.2/1.6 cm (x/y/z std); the trained object (cream cheese) (11, -6.8) vs most other names (5-6, -12): the noun moves the very
first plan by ~6 cm; by chunk 2 (hand moving) spread < 1 cm: committed (cf. E82/E84: reach set by scene + state). Wording alone
will not retarget the pick to a different object in a trained layout.
## s5_v1 harness results (held-out 20-29): libero_90 19 10/10 (frozen10 1/10); goal_task 1 0/10 (0/10; nothing found in 20 eps:
pairs/singles of goal skills 0/19); object_task 1 3/10 (frozen10 2/10; plan 'pick up the KETCHUP...' 1/8 on dev: in this layout
another object's memorised reach happens to land on the alphabet soup sometimes). NB frozen with 10-step replanning > 50-step
(object_task 1: 2/10 vs 0/10); 10-step also much better for supersets (E91 at 50 steps: 19 4/6, 47 2/6, 10_task 8 0/6).
## E95 COMPOSITION PROBES (outputs/meta5/p1, p2; steerlib/seqprog step options until 'lift', 'shift', assist 'place'):
- PHASE-SWITCHED composition (pick with skill A's wording, switch after the lift to skill B's wording): goal_task 9 'cream cheese
  on the rack' = 'put the cream cheese in the bowl' -> 'put the wine bottle on the rack': switch fires (t 52-59) but the VLA DROPS
  the cream cheese ~70-90 steps later mid-carry (foreign-object drop, cf. session 4 foreign adapters) 0/12; libero_90 25 (KS4,
  bowl on top of cabinet) with the GOAL-scene wording as B: carries 30-60 cm toward the goal scene's cabinet spot, 0/12.
- place assist (descend-until-contact then open, on a stall while holding): fired in 3/12, no success (descends ~1 mm: the arm
  barely moves under small downward actions while holding high).
- FRAME SHIFT of 'open the middle drawer' down 6/9/12 cm for goal_task 0 (bottom drawer): grasp heights not systematically lower,
  0/6 (the reach is not purely proprio-anchored at the handle).
- cross-layout superset (libero_90 49 tomato sauce, LR1 <- LR2 wording) 0/3; cross-scene superset (libero_90 7 KS1 <- goal 3) 0/3.
=> retrieval works within a scene; recombination across skills/scenes does not yet give first successes.
## E96 DISTILLING RETRIEVED SUCCESSES = LEARNING THE NEW INSTRUCTION (outputs/meta5/col, ad, arms; library/tools/distil.py):
plan on eps 0-9 with obs saved (47: 9/10, 72: 8/10, 10_task 8: 5/10) -> LoRA (rank 8, expert q/v, 300 steps, ~1 min) on the
successes, labelled (B) with the plan's wording or (C) RELABELLED with the new instruction. Eps 10-19:
  libero_90 47: A plan 9/10 | B plan + adapter 8/10 | C NEW instruction + relabelled adapter 9/10 (frozen 0/10)
  libero_90 72: A plan 8/10 | B 6/10 | C 9/10;  10_task 8: A 4/10 | B 6/10 | C 6/10.  Total A 21/30, B 20/30, C 24/30.
=> 3-9 successes found by retrieval, distilled under the NEW wording, teach the frozen VLA the new instruction (C >= plan on all
three); training on the plan's own wording (B) adds nothing. The relabelled adapter is a LEARNED SKILL: the library can store it
and later tasks can sequence or retrieve it without the retrieval trick. Sample efficiency: 10 episodes + ~40 s of training.
## adapt.py v2 (v1 kept as adapt_v1.py): v1 + obs saved on every run + DISTIL the best plan's successes relabelled with the new
instruction (tools/distil.py) -> check the learned skill on the last 3 episodes, choose it unless clearly worse -> store plan +
adapter (library/adapters/learned/) in the experience store; retrieval offers stored plans AND stored learned adapters under
the new instruction (transfer to related tasks). Run s5_v2 on libero_90 47, 72, 10_task 8, 20, 33, 71, 46 (in this order: 71
(red mug on plate) after 72 (white mug), 46 after 47 = same scenes, to see experience transfer).
## E97 THE LEARNED-SKILL ADAPTER READS THE INSTRUCTION (lab/e97_adapter_language.py; adapter 72_new, 26 chunks of the plan's
episodes, fixed seed; endpoint distance (cm, mean) to the frozen VLA's chunk under the PLAN wording = what it was taught):
  frozen:  new wording 5.4 | 'red mug' 5.7 | 'pudding to the LEFT of the plate' 5.5 | book/caddy 9.4 | empty 7.2
  adapter: new wording 2.1 | 'red mug' 2.4 | 'pudding left' 5.3 | book/caddy 8.4 | empty 7.0 | plan wording 3.9
=> selective: it moves the new sentence (and a one-word variant) onto the retrieved behaviour and leaves other instructions where
they were; not a scene habit. It does not ground the colour word (red ~ white), and it perturbs the plan's own wording (3.9 cm).
## s5_v2 held-out (20-29; frozen = frozen10, the same 10-step replanning): libero_90 47 5/10 (3/10; learned skill chosen, distilled
from only 4 successes: 5/7 on dev), libero_90 72 1/10 (1/10: the BARE instruction won on dev 3/4 vs the superset 3/5 and
was chosen -> held-out 1/10; the superset was 16/20 on dev in E96), 10_task 8 6/10 (1/10; learned skill from 2 successes, 7/11
on dev vs plan 2/5). Lessons: (1) dev selection on 4-5 episodes overfits -> v3 ranks arms by a posterior with 2 pseudo-
episodes at the retrieval score; (2) learned skills from 2-4 successes are high-variance (72: 0/3; 10_task 8: 7/11) -> v3 returns
the PLAN and stores the adapter (distilled from all the plan's wins, >= 5) for later tasks. frozen10 is clearly above frozen50
(47: 3/10 vs 0/10): 10-step replanning alone helps on new tasks.
## adapt.py v3 (v2 kept as adapt_v2.py): + bare instruction and dialect-pruned instruction (skills.prune_oov: unknown modifier
after 'the' before a known word: 'akita black bowl', 'red mug') always in round 1; posterior ranking; program = best plan;
learned adapter stored. Run s5_v3 on 14 meta-train tasks (KS3 19, 20, 18; LR1 47, 46; LR6 72, 70, 71; KS6 33; 10_task 8, 1;
object_task 1; spatial_task 2; goal_task 0).
## E99 WHY THE SUB-GOAL WORDING FAILS AND THE COMPOSITE SUCCEEDS (lab/e99_clause_phase.py; s5_v1 libero_90 19 run04 ep 10, a
success under 'turn on the stove and put the moka pot on it'; endpoint distance (cm) to the composite's chunk, fixed seed):
  chunk (t)        sub-goal 'put the moka pot on the stove' | 'turn on the stove' | EMPTY instruction
  0 (1)            12.9 | 11.1 | 5.1          8 (81, knob)   2.6 | 6.4 | 3.0
  2 (21)            6.4 |  9.5 | 1.9          10-14 (pot grasp/lift) 3.6-7.1 | 8-11 | 5-9
  4 (41)            8.7 |  3.6 | 4.2          16-24 (carry/place) 1.9-4.7 | 2.5-5.4 | 1.0-3.2
=> in a scene trained with ONE task the VLA's default (empty instruction) IS that task's motion (scene habit); a new wording
perturbs it most at the START (13 cm: the sub-goal sentence evokes other scenes' 'put X on the stove' plans), less once the
episode is under way. Retrieval of the scene's trained composite = removing that perturbation; the success predicate does the
rest. Consistent with E93 (object noun moves only the first plan) and E82/E84 (scene + state commit the reach).
## E100 A ZERO-EPISODE SIGNAL THAT PREDICTS WHICH RETRIEVED SKILL WORKS (lab/e100_habit_predictor.py; the 6 tasks adapted by v1/v2,
23 screened candidates with >= 2 trials; first 3 chunks of episode 0, fixed seed): habit = endpoint distance between the
candidate's first chunks and the EMPTY instruction's (the scene habit). Spearman(success rate, habit) = -0.57 (p 0.004);
Spearman(rate, distance to the new wording) = -0.22 (p 0.31). Winners sit 2.8-3.3 cm from the habit (19: composite 3.0 cm 15/16
vs new wording 8.3 cm 0/4; 47: 3.3 cm 4/5 vs 7.2 cm 0/5); the goal scene (10 tasks, no single habit) breaks it ('put the bowl
on the stove' 2.9 cm, 0/2). => the policy succeeds when the instruction lets it run what the scene memorised; a candidate's
agreement with the habit is measurable offline from the first frame. To re-test with the v3 tasks.
## 23:35 BUG (mine): an edit of steerlib/seqprog.py during the s5_v3 run (counterfactual-scene step option) left string steps
without the new 'cf' key -> every screening run crashed from ~23:16 (KeyError), so libero_90 47 and 46 were scored as 'none'
and 72 started without a scene key. Fixed; those three results deleted from outputs/adapt (and RESULTS.md) and re-run. Valid
v3 results: libero_90 19 10/10 (frozen10 1/10), 20 10/10 (0/10), 18 0/10 (0/10). Lesson: never edit library code a running
harness imports per run; develop in a copy.
## s5_v3 held-out (20-29) so far, vs frozen10: libero_90 19 10/10 (1/10), 20 10/10 (0/10), 18 0/10 (0/10; no frying-pan skill),
47 7/10 (3/10; superset 8/10 dev), 46 7/10 (6/10; alphabet soup is nearly trained in LR1), 72 10/10 (1/10; posterior ranking
now keeps the superset over a lucky bare-instruction streak: v2 1/10), 70 6/10 (2/10). Learned adapters stored for 19, 20, 47.
## s5_v3 final (held-out 20-29 vs frozen10): 19 10/10 (1), 20 10/10 (0), 18 0/10 (0), 47 7/10 (3), 46 7/10 (6), 72 10/10 (1),
70 6/10 (2), 71 0/10 (0), 33 7/10 (2), 10_task 8 9/10 (1; only 11 eps: wall clock under GPU contention from other users' jobs).
Total 66/100 vs 16/100. Stopped before 10_task 1 / object_task 1 / spatial_task 2 / goal_task 0 (GPU shared with other jobs at
97%, runs 2-3x slower; 10_task 1 hit the wall clock in round 1, deleted).
## E101 COUNTERFACTUAL-LAYOUT REACH GIVES FIRST SUCCESSES ON spatial_task (outputs/meta5/cfs; seqprog step 'cf': the trained layout's
recorded agentview frames (references/reach_frames.npz) for the first 6 chunks, then the real scene; wording = that trained
layout's instruction):
  spatial_task 2 'the bowl next to the plate' (layout 2): spatial-8 wording + layout-8 frames 2/3 | same wording, real frames 0/3
  spatial_task 0 'the bowl NOT between the plate and the ramekin' (layout 0): layout 1 ('next to the ramekin') 2/2; the other 8
    layouts 0/16 (1 ... 9 x 2 eps)
  spatial_task 4 'the bowl on the top of the wooden cabinet': layout 9 wording +- frames 0/6
=> the other bowl of a layout sits where another layout's TRAINED bowl was; showing that layout for the reach sends the hand
there, and the real scene takes over for the grasp and the place. A bandit over counterfactual layouts finds it (spatial_task 0:
the right one is not the best text match). -> adapt v4.
## s5_v4 (counterfactual-layout arms, 1 episode each for 14 arms): spatial_task 0 held-out 0/10 (frozen10 0/10): no arm succeeded
in screening; spatial_task 2 round 1 also 0 on all 9 layouts (stopped). Frames were applied (episode npz = the layout's frame).
RELIABILITY CHECK (outputs/meta5/cfrel, eps 0-9, one plan each): spatial_task 0 layout-1 plan 9/10 (the only failure is
episode 5 = exactly the episode v4 gave that arm), spatial_task 2 layout-8 plan 6/10 (frozen 0/10 both). => mechanism reliable,
screening with one episode per arm fooled by hard initial states. v4b: best text arm + 6 best layouts x 2 episodes, top 2 x 2.
Run s5_v4b on spatial_task 0, 2, 4.
## E100 re-test with the v3 tasks (53 screened candidates, 13 task runs incl. repeats of the same task across versions, so not
fully independent): Spearman(success rate, habit distance) = -0.56 (p 1.4e-5); vs distance to the new wording +0.09 (p 0.52).
## s5_v4b spatial_task 0 HELD-OUT 10/10 (frozen10 0/10): round 1 picked layout 1 (2/2; the 5 other layouts and the text arm 0/2),
round 2 4/4; program = 'pick up the black bowl next to the ramekin ...' + layout-1 frames for the first 6 chunks. 19 episodes.
## s5_v4b spatial_task 2 HELD-OUT 6/10 (frozen10 1/10): round 1 layout 8 2/2 (others 0/2), program = spatial-8 wording + layout-8
frames for 6 chunks; 19 episodes (wall clock under GPU contention).

# SESSION 6 (2026-12-07 11:37-) WEIGHT PROGRAMMING / META-LEARNING IN WEIGHT SPACE (internal-only rule)
## 11:40 start. Harness: scripts/adapt.py --internal, --demos K (LIBERO-90 replayed demos: 6 saved chunk starts + 60 actions each),
built-in demolora (rank-8 expert q/v LoRA, 300 steps, lr 1e-4). No session-6 results yet. Plan: (1) demolora --demos 1 panel
(12 libero_90 meta-train tasks, held-out 20-29) as the baseline to beat; (2) offline: one-demo adapters for all 63 libero_90
meta-train tasks (E102), offline score = action error on the task's OTHER demos (library/tools/wspace.py); (3) task-delta
anatomy (layers, rank, shared directions); (4) meta-learned prior in weight space (multi-task adapter trained on other scenes
-> zero-shot; prior as init for one-demo fit; basis of task adapters + coefficients), leave-scene-out validation.
Validation scenes (meta-train, kept out of the prior for honest numbers): KITCHEN_SCENE1 (6-10), KITCHEN_SCENE6 (33, 34),
LIVING_ROOM_SCENE3 (55-59), STUDY_SCENE1 (73-76).
## E102 ONE-DEMO ADAPTERS FOR 58 libero_90 META-TRAIN TASKS (lab/e102_task_adapters.py; baseline recipe = demolora; ~25 s each;
library/adapters/s6_task/l90_<t>_d0.pt; outputs/s6/e102.json). Offline score = mean |pred - executed| / action std over the first
10 actions of every saved chunk start of the task's OTHER demos (fixed noise seed; tools/wspace.score): frozen 0.590, one-demo
adapter 0.465, on its own demo 0.250 -> it mostly memorises (6 chunk starts per demo).
## s6_demolora1 = THE BASELINE (scripts/adapt.py --entry demolora --demos 1 --internal, held-out 20-29, frozen10 in brackets):
 0: 10/10 (0) | 6: 4 (1) | 9: 5 (0) | 18: 0 (0) | 27: 0 (0) | 33: 0 (2) | 36: 0 (0) | 47: 2 (3) | 57: 2 (1) | 71: 4 (0) |
 74: 6 (0) | 87: 0 (0)  => 33/120 vs frozen 7/120. 0 adaptation episodes, 4-16 min per task incl. evaluation.
 Offline vs sim: weakly related (33: offline 0.79 -> 0.60 yet sim 2 -> 0).
## E104 ANATOMY OF A ONE-DEMO TASK DELTA (lab/e104_delta_anatomy.py, 58 adapters, expert q/v rank 8):
 - every layer moves, q 0.38-0.59 (largest L0 and L15), v 0.21-0.28; effective rank of a slot 2-7 of 8: the v projections of the
   ODD (cross-attention) layers use more rank (6-7) than the even (self-attention) ones (3-5);
 - a SHARED component: cosine(task delta, mean delta) 0.40, ||mean|| = 0.40 of a task delta; pairwise cosine same scene 0.21,
   other scene 0.14;
 - after removing the mean the task deltas have a FLAT spectrum (first 5 PCs 20%, 20 PCs 52% of 57): no low-dimensional task basis
   at the one-demo level (each delta is mostly task/demo-specific; part of that is overfitting noise).
## E103 MULTI-TASK PRIOR IN WEIGHT SPACE DOES NOT TRANSFER TO NEW SCENES (lab/e103_prior.py, leave-scene-out: 47 tasks / 122
demos of 10 scenes train one rank-16 expert q/v LoRA; 16 tasks of the 4 validation scenes):
 offline error frozen 0.520 | one demo from scratch 0.445 | PRIOR ZERO-SHOT 0.663 (worse than frozen) | prior + 1 demo 0.482.
 First run (lora.train: fixed example order, batch 1) was worse (0.710): the trainer forgets earlier tasks on many-task data ->
 tools/wspace.fit_mt (shuffled, accumulated batches, cosine lr). Even with it, the prior is worse than frozen on its own TRAIN
 tasks' demos (e.g. task 0 0.84 vs 0.75): a shared low-rank change cannot hold 47 scene-specific trajectories (rank 16, 600x8
 examples) and its average moves every scene the wrong way. => across scenes, behaviour does not live in a shared weight
 direction; zero-shot transfer to new scenes through a weight prior is negative.
## E105 ONE-DEMO RECIPES, offline (12 tasks, lab/e105_recipe.py; base = 0.452): odd (cross-attention) layers only 0.445 (half the
parameters), rank 2 0.454, v only 0.467, even (self-attention) layers only 0.474, shuffled batched 200x4 0.471, 100 steps 0.472,
800 steps 0.442. All within noise: the task change is LOW-RANK (rank 2 = rank 8) and sits at least as well in the
cross-attention layers (the layers that read the prefix: instruction + image KV) as everywhere.
## E107 META-LEARNED INPUT SUBSPACE (shared A from 47 other-scene task adapters, fit B only): first 4 val tasks shared 0.466,
random fixed A 0.446, full LoRA 0.470 -> no gain from the shared subspace (killed early: GPU contention, see below).
## 13:40 OPERATIONS: offline GPU jobs during an adaptation run slowed episodes to ~100 s (3 processes on the GPU): s6_v6 task 6
practice round (a0 4/10 on eps 0-9) was killed at 15 min (scores as frozen; rerun later). adapt.py v6 now sizes practice rounds
from measured s/episode; no GPU experiments while an adaptation child runs.
## E106 WHERE A ONE-DEMO TASK LIVES (lab/e106_layer_local.py, 6 tasks, adapter on ONE expert layer, q/v rank 8; fraction of the
all-layer offline gain): L0 0.11, L1 0.24, L2 0.20, L3 0.31, L4 0.39, L5 0.60, L6 0.57, L7 0.55, L8 0.51, L9 0.53, L10 0.52,
L11 0.61, L12 0.53, L13 0.67 ... -> the task change is carried by the MIDDLE/LATE expert layers; one late layer gives ~60% of it,
the first layers (where the session-3 motion knobs act) little.
## s6_v6 (demo -> a0, practice in rounds of 6-8 episodes, recompile, keep the best by practice tally), held-out 20-29:
 first version (recompile from scratch with the shuffled recipe on demo + own wins, always replace): 9 0/10 (demolora 5),
 33 0/10 (0). v6b (recompile FROM the current adapter, keep by tally): 71 3/10 (demolora 4), 74 4/10 (6; practice on dev eps:
 a0 7/8, a1 4/6, a2 6/6 -> held-out 4/10: held-out 10-episode numbers are noisy). No gain over demolora -> stopped.
## E109 OPEN-LOOP DEMO REPLAY FROM OTHER INITIAL STATES (programs/templates/replay_program.py: on_step returns the demo's action
t, then the frozen VLA; adaptation-only data generator): demo 0 of libero_90 9 7/8, 18 8/8 (demolora 0/10 held-out!), 36 2/8
(demolora 0/10). LIBERO's initial-state variation is small, so ONE demonstration becomes many successful trajectories with
real observations in ~1.5 min of simulation. -> adapt.py v7: replay (12 episodes) -> compile demos + replays (400 steps) ->
practise/recompile (v6b) on the remaining 8 episodes. Running as s6_v7 on the 12-task panel.
## s6_v7 (12 replays -> compile 400 steps -> practise 8), held-out 20-29 vs demolora1: 9 3/10 (5), 18 2/10 (0), 36 0/10 (0).
 Task 18: 12/12 replays succeeded but the adapter went 0/8 in practice: it follows the demo's coarse path, then ends 7 cm off in x
 and 5 cm too high at the grasp (frying-pan handle); the task needs ~1 cm precision.
## E110 TRACKING TEACHER + DART LABELS (programs/templates/track_program.py; outputs/s6/track; libero_90 18, eps 0-7):
 executed = demo action + KP*(reference eef - eef) + OU noise; saved label = clean corrective action.
 - reference = demo eef at chunk starts, linearly interpolated, look-ahead 2 steps: 4/8 even without noise (velocity bias);
   same-time error KP 8: 5/8; the interpolated path is 1-2 cm off the open-loop path, enough to fail this task.
 - reference = per-step eef of successful open-loop replays (recorded by the program): noise 0 8/8, noise 0.2 4/8.
 - compiled (400 steps, lr 1e-4, baseline recipe), dev eps 12-19: A demo + 8 clean tracking runs 1/8; B + 8 noisy 0/8.
 - WHY: the adapter is UNDERFIT on more data. Offline error (wspace.score) on its own training runs: A 0.337 (the demo-only LoRA,
   never trained on them, 0.372; frozen 0.573); B on its noisy corrective runs 0.412 = frozen 0.421: the corrective labels are
   not learned at all. 400 steps over 17 episodes x 16 chunks = ~1.5 passes per chunk (one-demo LoRA: ~19). This also explains
   why v7's replays (more data at the same steps) did not beat one demo.
 - same data, shuffled batched recipe (fit_mt accum 4): lr 1e-3 300 steps (82 s) train-noisy 0.266 / held-out noisy runs 0.296;
   lr 3e-4 600 steps 0.267/0.301; baseline recipe 1200 steps 0.322/0.333. Sim, dev eps 12-19: C (demo + clean + noisy, mt lr 1e-3)
   1/8; Cc (demo + clean only, same recipe) 2/8 (+1/4 on 12-15 with --save-obs). Cc's failures follow the path and arrive 2-4 cm
   high and 2-5 cm off in x at the grasp: the hover-above-target mode of sessions 3-4. DART corrective labels did not help here.
## E108 RESULT (lab/e108_transfer.py, 37 tasks in 10 scenes, offline error on demos): own adapter on its other demos -0.124 vs
 frozen; task A's adapter on scene-mate task B +0.035 (HURTS; helps in 36% of 198 pairs). Gain correlates weakly with instruction
 word overlap (r 0.26); positive transfers are tasks sharing the same grasp (book right under->on shelf 0.36, butter back->front
 drawer 0.16). Instruction swap (A's adapter on A's demos, B's instruction): error rises by 0.064 of the 0.124 gain => a one-demo
 adapter is about HALF instruction-conditional (keyed on the words), half an unconditional scene/trajectory bias.
## s6_v8 = v7 + E110 recipe for replays/recompiles (adapt_v7.py kept): 12-task panel running (held-out 20-29).
 Prepared lab/e111_prior_fit.py = E103 with lr 1e-3 (E103's prior was worse than frozen even on its TRAIN tasks: underfit, lr 1e-4,
 600 x 8 examples ~ 2 passes) - run after the panel.
## 17:00 OPERATOR REDIRECT: v8 is better fine-tuning; from now on WEIGHT PROGRAMMING (understand the internals, write the task into
the weights by hand / in closed form; report every programmed result next to demolora and v8).
## E112 INSTRUCTION -> VALUE ASSOCIATIONS AS RANK-ONE EDITS (lab/e112_instr_assoc.py; outputs/s6/e112.json):
 In the expert's cross-attention layers (odd L) v_proj maps the VLM's cached prefix values (64 + 64 image tokens, 48 language, 1
 state; 320-d) into what the action tokens read. Edit dW_L = u_L k_L^T: key k = C^-1 kbar / (kbar^T C^-1 kbar), kbar = mean
 language-token value of the task's instruction at L, C = second moment of all prefix tokens of 63 tasks x 2 obs (22k tokens) ->
 writes u on this instruction's words. u_L (320 numbers) fitted to ONE demo (flow loss, Adam lr 1e-2, 200 x 4, 32 s), 8 odd layers
 = 2560 numbers (rank-8 LoRA q/v: ~150k).
 (a) DISSECTION (task 9, relative change |dW x|/|W x| of the odd-layer v outputs): trained adapters write mostly on the IMAGE
   tokens, especially the wrist camera: v8 adapter L15 img 0.45 / wrist 0.67 / lang 0.17, L1 0.18/0.30/0.09, L3 0.23/0.38/0.10;
   demolora the same pattern at 1/3 the size (L15 0.15/0.20/0.09). The trained task change = how the expert READS THE IMAGES.
 (b) offline error on held-out demos 1-2 (frozen / demolora / association): 9 0.555/0.474/0.484, 6 0.708/0.536/0.540,
   71 0.441/0.388/0.379, 74 0.451/0.485/0.520, 0 0.753/0.472/0.485, 18 0.561/0.373/0.381; mean 0.578/0.455/0.465.
   => an instruction-keyed value written in 8 rank-one edits carries as much of the one-demo task as a LoRA, offline.
   Specificity (scene-mates with their own instruction, change vs frozen): mostly +0.00-0.05, but minimal pairs LEAK: 6 (bottom
   drawer) -> 7 (top drawer) +0.19, 74 -> 75 +0.22, 71 (red mug) -> 72 (white mug) +0.09: the mean-over-words key is shared by
   instructions differing in one word. Running KEYMODE=lang (C = other instructions' word tokens).
## s6_v8 panel so far (held-out 20-29; demolora1 in brackets): 18 2 (0), 9 6 (5), 36 3 (0), 6 7 (4), 71 10 (4), 74 6 (6), 0 4 (10),
 27 1 (0), 33 1 (0), 47 8 (2).
## s6_v8 FINAL (held-out 20-29; demolora1 / frozen10): 18 2 (0/0), 9 6 (5/0), 36 3 (0/0), 6 7 (4/1), 71 10 (4/0), 74 6 (6/0),
 0 4 (10/0), 27 1 (0/0), 33 1 (0/2), 47 8 (2/3), 57 8 (2/1), 87 3 (0/0) => 59/120 vs demolora 33/120 vs frozen 7/120 (20 episodes:
 12 replays + 8 practice that never changed the program). Better FINE-TUNING (data x recipe), the reference for weight programming.
 Regression on task 0 (10 -> 4): the replay-trained adapter is worse there than the one-demo LoRA (practice 4/8 too).
## E112b key whitened against other instructions' words (KEYMODE=lang): leak 6->7 +0.19 -> +0.12, 74->75 +0.22 -> +0.17; target
 held-out 6 0.540 -> 0.549, 74 0.520 -> 0.499. Partial fix: the minimal-pair words still share most of the mean key.
## E112 IN THE SIMULATOR = s6_assoc1 (adapt_assoc.py: tools/compile_assoc.py from demo 0, key mode 'all', 0 episodes; held-out
 20-29; demolora1 / v8 / frozen10): 9 3 (5/6/0), 6 4 (4/7/1), 71 2 (4/10/0), 0 9 (10/4/0), 18 0 (0/2/0), 74 5 (6/6/0),
 47 1 (2/8/3), 57 3 (2/8/1), 36 0 (0/3/0), 27 0 (0/1/0), 33 0 (0/1/2), 87 0 (0/3/0) => 27/120 vs demolora 33 vs v8 59 vs frozen 7.
 The programmed edit = 2560 fitted numbers (+ 2560 closed-form key numbers) vs 322,560 for the rank-8 LoRA (126x fewer): it
 recovers 77% of the LoRA's simulator gain (+20 vs +26 successes), the same fraction as offline (80%, 63 tasks: frozen 0.543,
 demolora 0.428, association 0.452).
## E113 ZERO-SHOT VALUES (lab/e113_values.py: the association fitted on every libero_90 meta-train task, 63 x 35 s;
 lab/e113_predict.py): STRUCTURE of the 63 values (8 x 320): not low-dimensional (top 5 PCs 27%, top 20 62% of the centred
 variance), shared mean (cos to mean 0.46), cos same verb 0.21 = different verb 0.20, same scene 0.29. => the value written on the
 instruction's words is a SCENE-specific motion correction, not a verb/skill code.
 Leave-scene-out (16 tasks of the 4 validation scenes, error on all their demos, own key + predicted value): frozen 0.531 | mean
 value 0.553 | ridge(kbar -> u) 0.552 | softmax kNN 0.584 | nearest neighbour 0.633: every predictor HURTS (as E103 for the LoRA
 prior). Zero-shot transfer of a written task to a new scene fails also in this 2560-d programmed space.
## E114 ANATOMY OF v8's ADAPTER (lab/e114_v8_anatomy.py; dense per-slot deltas through hooks, held-out demos 1-2), task 9:
 frozen 0.555, full 0.462 | q only 0.452 | v only 0.435 | odd layers 0.439 | even layers 0.443 | rank 1 per slot 0.442 | rank 2
 0.448 | L15 alone 0.543 | L1 alone 0.540 | odd-layer v on image tokens only 0.501, agentview 0.517, wrist 0.534, language 0.513,
 state 0.535. => massively REDUNDANT: any half of the adapter (q or v, odd or even layers) or its rank-1 truncation carries the
 whole effect; a single layer does not. The behavioural change is low-dimensional and reachable from many places.
## E116 IS A ONE-DEMO TASK A BIAS? (lab/e116_bias.py, steerlib/wprog.Vec: ONE 720-number vector added to the expert residual after
 layer L, every action token and flow step, NO key, fitted to demo 0; held-out demos 1-2; frozen / demolora / association / vec):
 9 0.555/0.474/0.484/L7 0.477 (L11 0.541, L15 0.572, L3+7+11 0.483); 6 0.708/0.536/0.540/L7 0.543 (L11 0.558, L15 0.708);
 71 0.441/0.388/0.379/L7 0.420. => a one-demo task is mostly a constant BIAS of the action expert written at its MIDDLE (L7);
 late layers cannot carry it (cf. E106 where a full LoRA on one late layer could). Simulator panel s6_vec7 queued.
 E116 all 6 tasks (frozen/demolora/assoc/vec L7/vec L3+7+11): 0 0.753/0.472/0.485/0.604/0.505, 74 0.451/0.485/0.520/0.472/0.549,
 18 0.561/0.373/0.381/0.497/0.452; MEAN 0.578/0.455/0.465/0.502/0.488. CORRECTION: "mostly a bias" holds for 9 and 6 only; on
 average one 720-number vector recovers 62% of the one-demo LoRA's gain, three 73%, the instruction-keyed association 91%:
 tasks 0 and 18 need a state-dependent change (the association's attention to the instruction words varies with the state).
## E113 leave-task-out within a known scene (47 tasks; a new goal in a scene whose other tasks have values): frozen 0.603 |
 mean of scene-mates 0.604 | ridge 0.601 | kNN 0.627 | NN 0.652: nothing transfers between goals of the same scene either.
## s6_assocrep (adapt_assoc_rep.py: 12 open-loop replays + association fitted on demo + successful replays, 300 steps; same data as
 v8): 9 5/10 (assoc from the demo 3, demolora 5, v8 6), 6 4/10 (4, 4, 7).

# SESSION 7 (2026-12-10) WEIGHT-SPACE PROGRAMMING - compile the internal controller, remove the failure direction
## E118 WHAT THE EXPERT CAN READ FOR THE COMPILED CONTROLLER (lab/e118_capture.py, e118_probe.py; 139 episodes, 2399 chunks:
dest_swap_kb swaps 0/2/4/5/7/9 + frozen spatial 0-9 and swaps; expert MLP inputs at L0/1/2/4/8, token-mean):
 holding AUC 0.97 (L0) - 0.99 (L1+); eef xy R2 0.95 (L0), 0.99 (L1+); PLATE DISPLACEMENT (tracker delta) leave-layout-out R2 < 0
 at every layer; teacher command (when on) R2 0.6/0.3 by episode only. => the expert does not carry where the plate is.
## E119 A PROGRAMMED HEAD COULD SEE THE PLATE, NOT WHERE IT IS (lab/e119_kv_read.py, e119_probe.py; inputs of the odd expert
layers' own k_proj/v_proj = the VLM's post-RoPE prefix keys and values, 64 agentview tokens, 407 frames):
 plate-token detection from keys, leave-layout-out AUC 0.98 (L1), 0.976 (L3), 0.975 (L5); argmax token on the plate 79%.
 Token order verified: token (r, c) = 180-rotated image block (32 px). Token grid position from keys R2 0.99 (row) / 0.86 (col)
 (RoPE), from values only 0.81 / 0.78 (content). Plate position read as attention(detector) x value-decoded position: median
 error 16 cm (plate-weighted decoder 11-12 cm; L7/11/15 the same); with true token centres 5.9 cm.
## E120 toy fit of 1-6 programmed heads (+ sink, RoPE keys, shared values) on the same inputs: 10.6-11.4 cm median. The VLA's
frozen K/V do not support reading the plate position to better than ~11 cm in one layer => the tracker part of dest_swap_kb
(5 cm feature tracking against a stored reference frame) has no linear/one-head counterpart inside the network.
## E121 WHERE PROPRIO SHUTS THE DESCENT (lab/e121_descent_source.py; 29 failed kb hovers, lever on; B = believed eef moved to the
memorised place point; fraction of B-A in executed x10/y10/z10 when the STATE token's K/V read is patched from B):
 all odd (cross-attn) layers 0.85/0.94/0.93, all even 0.18/0.18/0.30; L3 0.54/0.55/0.67, L1 0.16/0.29/0.33, L2 0.17/0.18/0.29,
 every other layer <= 0.11. E121b per KV head: L1 group 3 (q heads 10, 11), L3 group 1 (q 3, 4, 5) 0.31/0.41/0.45, L3 group 3
 (q 10, 11) 0.14/0.19/0.24; all other groups 0. => a 3-KV-head PROPRIO CIRCUIT carries the pull and the descent decision;
 pull and descent move together in every head (no head separates them).
## E122 SUBTRACTING THE PROPRIO-XY DIRECTION MAKES IT WORSE (lab/e122_proprio_edit.py; P = Jacobian of the state token's K/V
w.r.t. eef x, y, consistency cos 0.83-0.84; W <- W (I - P P^T) on the circuit's k/v rows):
 hover z10 frozen +0.47 cm (P(descend) 0.24) -> circuit edit +2.3 (0.10), all groups +2.4, L3 only +1.4, keep half +1.4,
 reversed +3.0; virtual frame -4.4 (0.72). Damage on trained chunks 0.6-2.5 cm. => there is no 'hover direction' to subtract:
 the descent needs a POSITIVE proprio match with the memorised point (anchor, not a failure feature).
## E123 THE EXPERT KNOWS IT IS OVER THE PLATE (lab/e123_overplate.py): 'holding & within 4 cm of the (moved) plate' vs 'holding
& > 8 cm', leave-layout-out AUC L0 0.80, L1 0.90, L2 0.92, L4 0.91, L8 0.92 (swap layouts alone the same; proprio-only 0.62).
Within 6 cm: 0.93-0.94. E123b: the hand-to-plate error vector is NOT readable (R2 0.35/0.55, proprio-only 0.27/0.45).
## E124 COMPILED DESCENT RE-ROUTE (steerlib/wcircuit.py: APPENDED SwiGLU units; lab/e124_descent_circuit.py): two units added
to expert L4's MLP (2048 -> 2050; 4,320 numbers = 0.001% of the 450M weights; no original weight changed) = a clipped ramp:
gate = alpha x logistic probe 'holding over the plate' (E123, bias through a constant row, CV 5.6%), output = closed-form z knob
(prerelease L4) x DZ. Offline (29 hover frames, 21 far-transport frames, 33 trained chunks):
 alpha 1 DZ -0.08: hover endpoint z -2.5 -> -5.4 cm, executed z10 +0.5 -> +0.1; transport unchanged; trained free-hand change 0.85 cm.
 alpha 3 DZ -0.4: hover z10 -2.5, P(descend) 0.24 -> 0.55 (virtual frame 0.72); transport P(descend) 0.29 -> 0.33; trained
 chunks change 12.8 cm (it fires on trained holding chunks near the plate too: gate 15) - margin 2: hover 0.41, change 9.7 cm.
 Sim (with_circuit.py wrapper; harness note: ctx.patch of a submodule deletes it on restore -> Circuit.install patches _modules):
 fixeddose lever + circuit swap 2 eps 10-19 0/10 (the fixed-dose lever drifts 7-16 cm in x: the circuit never fires);
 dest_swap_kb + circuit 4/10 (kb alone ~4/10): remaining failures are 5-9 cm x misalignments at placing height, not hovers.
## RE-ANCHOR TEST (programs/candidates/reanchor.py, mechanism test with the tracker's delta): while holding, the state token's K/V
read at expert L1/L3 shifted by -J.delta (J by finite differences on the first frame): swap 2 eps 10-19 0/10 (gain 1: carry ends
~6 cm of the 15.6 cm toward the plate; gain 2: ~10 cm; both drift +6-10 cm in x), + open-loop lever 0/10 (y reached, x +8-14 cm).
=> the proprio anchor read by the 3-head circuit SATURATES (as E10's state shifts): it can be bent ~10 cm, not moved 15-20 cm,
and it does not fix the x drift that dest_swap_kb's feedback corrects. Target 2 status: the failure is an anchor with a ~10 cm
reach, located in 3 KV heads; neither subtraction (E122) nor a linear re-anchor (this test) moves it far; the image-based
over-plate descent route exists (E123/E124) but swap failures are xy misalignments first.
## E125 DEDICATED TASK PATH, offline (steerlib/taskpath.py, lab/e125_taskpath.py; 6 libero_90 tasks, demo 0 -> held-out demos 1-2):
 appended units at expert L3/L7/L11, 2k = 8 per layer (k = 4 up/write pairs as clipped-ramp unit pairs). GATE (closed form):
 logistic detector of 'this instruction in its scene' on the MLP input, positives = demo frames x instr (late flow steps,
 token mean), negatives = the same frames x the 12 bank instructions sharing most words (minimal pairs) + bank (demo 0 of all
 63 meta-train libero_90 tasks, 3 frames). Training-set gates: pos a >= 4.7, hard negatives max 0.2, bank max -1. WRITES: up rows
 and write vectors fitted on demo 0 through the fixed gates (flow loss, Adam 1e-3, 200 x 4). Size: 24 units, 51,840 numbers
 (17,280 fitted) = 0.012% of the weights; the 2048-unit MLPs are untouched.
 error frozen / demolora / assoc / TASK PATH: 9 .555/.474/.484/.488, 6 .708/.536/.540/.534, 71 .441/.388/.379/.395,
 0 .753/.472/.485/.504, 74 .451/.485/.520/.534, 18 .561/.373/.381/.460; mean .578/.455/.465/.486 (75% of the LoRA gain).
 Gates out of sample: own held-out demos 0.5-0.85; most scene-mates <= 0.03; minimal pairs 0.10-0.16 and they LEAK:
 6->7 (bottom/top drawer) .626 -> .770, 74->73 .458 -> .592, 74->75 .402 -> .517 (the writes are large; a 15% gate moves a lot).
## E125b + SPECIFICITY BY CONSTRUCTION (lab/e125b_taskpath_protect.py): detector negatives also old-task frames (trained spatial
 1-9, goal 1/4/6/8/9; NOT the 4 --damage tasks), and a PROTECT loss: flow loss towards the frozen chunk on the demo frames under the
 4 most similar instructions and on old-task frames (lam 1). Error: 9 .494, 6 .600, 71 .418, 0 .517, 74 .505, 18 .406; mean .490
 (72% of the LoRA gain; E125 .486). Leaks: 6->7 +.007 (was +.144), 74->73 +.014 (+.134), 74->75 +.028 (+.115), 9->10 +.011,
 71->72 -.002, others <= +.011. => the programmer fixes WHERE the change may act (gate + protect set), the demo fixes WHAT; the
 same mean gain with the minimal-pair leak removed. Entry: library/adapt_taskpath.py (tools/compile_taskpath.py,
 programs/templates/circuit_program.py).
## s7_demolorab = the FAIR one-demo LoRA baseline (--entry demolora_b: shuffled batch 4, lr 1e-3, cosine; --demos 1 --internal
--damage; held-out 20-29; damage = the adapted program on 4 trained tasks (goal 2, spatial 0, object 0, libero_10 2), eps 20-24,
frozen 19/20): 0 10/10 (dmg 0/20), 6 4/10 (16/20), 9 6/10 (0/20), 18 4/10 (0/20), 71 5/10 (1/20), 74 6/10 (16/20) => 35/60 on
the new tasks (frozen 1/60) but trained-task success 19 -> 0-1/20 on four of six tasks: the always-on one-demo adapter overwrites
the old skills. (Operations: a background `until ! pgrep -f <tag>` wait loop matches itself; the queued task-path run waited on it.)
## 13:55 OPERATOR NOTE: a routed LoRA (attached only when instruction/scene match) is one of our tools; GPT-6.2 Astra may be
consulted read-only for weight programming until 15:55 (ideas from it are marked [ASTRA]).
## E126 [ASTRA] DIFFERENTIAL ATTENTION-MASS READOUT of the plate position (idea and math from GPT-6.2 Astra, 14:05; implemented and
tested here: lab/e126_astra_mass.py). Two query heads per axis with logits s_i +- eps c_i against a reference token of value 1:
(h- - h+)/(2 eps) = p(1-p)(cbar - c_r) + O(eps^2), linear in the plate coordinate; c_i = key-decoded PLATE-CENTRE coordinates
(ridge on the RoPE'd keys, plate-weighted, sub-token target), s = plate score. Leave-layout-out (407 frames): cbar median 7.5-8.1 cm
(p75 10.3-10.8) at L1/L3/L5; exact 4-head emulation eps 0.02 7.6-7.9 cm (eps 0.1: 17.8, second-order terms). Better than E119/E120
(11-16 cm) - the gain comes from regressing the plate centre (not the token centre) from keys - but not the ~3 cm placing needs
(part of the floor is label noise: plate pixel = projected place point). Not built into the network.
## s7_taskpath (library/adapt_taskpath.py = E125b recipe; --demos 1 --internal --damage; held-out 20-29; 0 episodes):
 0 8/10 (dmg 19->19/20), 6 1/10 (18), 9 1/10 (13: libero_spatial 0 'pick up the black bowl ... place it on the plate' 0/5, the
 gate fires on the near-synonymous trained instruction), 18 0/10 (18), 71 0/10 (20), 74 5/10 (18) => 15/60 new-task (frozen 1/60),
 damage mean 17.7/20 (frozen 19). vs demolora_b 35/60 with damage 0, 16, 0, 0, 1, 16 /20.
 => the dedicated path protects old tasks by design (except a near-synonym) at 0.012% of the weights, but compiles less of the
 task than a LoRA in closed loop (offline 72% of the gain -> sim 14/34 of the gain over frozen). Gates measured offline at 0.5-0.85
 on the task's own unseen states: partial firing in closed loop is the likely loss (circuit_probe.py logs it; not yet run).
 Adaptation took 7-16 min (protect examples + 200 steps x 8 passes; slowed by my concurrent offline GPU jobs): too close to the limit.
## [ASTRA] Q2 (14:20, proprio anchor): hypothesis = the 3 heads recognise a LOCAL match; one Jacobian does not predict the finite
displacement F(s - delta) - F(s) over 15-25 cm, so gain >1 strengthens the pull while leaving the descent-triggering manifold.
Proposed edit: residual MLP after the heads' k/v_proj on the state slot fitted (ridge on fixed ReLU features) to the EXACT finite
shift; cheapest test = the exact patch from a paired (eef - delta) pass. Implemented as reanchor.py MODE=exact (closed-loop
oracle: state K/V from an extra pass with eef - delta every chunk while holding); sim test queued after the panels.
## [ASTRA] Q3 (15:00, task path vs LoRA in closed loop): likely causes = (1) partial gates (0.5-0.85) attenuate the correction on
the task's own unseen states, (2) k=4 x 3 layers may underfit critical moments (grasp, gripper), (3) offline error underweights
the executed prefix. First test proposed by Astra: keep the fitted (u, w) and replace the learned gate by the routed hard
episode gate -> library/adapt_routedpath.py (+ programs/templates/routed_path_program.py), reusing s7_taskpath circuits and
s7_routed keys (no new training); queued as s7_routedpath.
## s7_routed (library/adapt_routed.py: demolora_b adapter + steerlib/router.py episode switch from the VLA's own key = VLM L2
mean language-token and agentview-token outputs; threshold midway between own (0.9997) and the most similar library instruction
(0.93-0.95)): 0 10/10 (dmg 19/20), 6 5/10 (18), 9 7/10 (18), 18 2/10 (20), 71 3/10 (19), 74 6/10 (18) => 33/60 new-task with damage
 mean 18.7/20 (frozen 19), vs the same adapter always on (demolora_b) 35/60 with damage 0, 16, 0, 0, 1, 16. The router never
 fired on the 4 trained tasks (incl. libero_spatial 0 for task 9, where the gated task path did). Routing by the VLA's own
 instruction key keeps the one-demo LoRA's gain and removes its damage.
## 16:20 OPERATOR: the weight programmer must work WITHOUT demonstrations. library/adapt.py -> v9 (v8 kept as adapt_v8.py):
 - no demo: v4b teachers (retrieved trained skills whose execution contains the goal, skill sequences, counterfactual-layout
   frames, experience store) generate successes -> distilled LoRA relabelled with the new instruction (E96; MIN_DISTIL 1, E99) ->
   ROUTED by the VLA's own instruction x scene key (steerlib/router.py; key frame = first saved adaptation frame) -> the final
   program only attaches the adapter (internal-only); the text-level plan is never evaluated.
 - with demos: v8 unchanged, final adapter routed the same way.
 - Caveat for the panel: library/skills/experience.jsonl already holds session-5 records for some of these meta-train instructions
   (e.g. 'close the microwave', 'turn on the stove'): v4b retrieves them as arms (library memory, not a fresh zero-shot).
 Queued: s7_v9_nodemo and s7_selfimit_nodemo (--demos 0 --internal --damage) on goal_task 0 1 4 9, object_task 1 2, 10_task 8,
 libero_90 19 20 33; the frozen VLA is evaluated on the same held-out states in every row.
## s7_routedpath [ASTRA test] (task-path units of s7_taskpath, gate replaced by the routed hard episode gate; no training):
 0 10/10 (dmg 17/20), 6 2/10 (17), 9 2/10 (19), 18 1/10 (19); stopped before 71/74 to start the operator's no-demo panel.
 First 4 tasks: routedpath 15/40 vs taskpath (learned gate) 10/40 vs routed LoRA 24/40. => the partial gate costs a little;
 the main loss is CAPACITY (k=4 units x 3 layers, 17k fitted numbers) vs the rank-8 LoRA. Routing (not gating) is the right
 protection; capacity is the lever for the programmed path.
 Note: from 16:27 an unrelated GPU training job (not ours, left untouched) shares the GPU; adaptations take ~21 min instead of 13.
