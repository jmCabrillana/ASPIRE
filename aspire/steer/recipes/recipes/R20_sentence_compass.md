# R20 · Sentence compass (steer with the plans the VLA's own sentences evoke) + plan clock (let go)

**Symptom.** The VLA has the skill but not this pairing or place ("Put the cream cheese on the rack": both words known, never together). It goes to the
memorised object, or hovers, and you want to move the hand without training, stored vectors or a Jacobian.

**What the language space encodes (this VLA, all offline, against nulls).**
- The vocabulary is intact (embedding table moved 0.08 %, layers 1.6 %), but the VLA does not think in it: hidden states of image patches decode to noise,
  words decode to themselves. No "cheese", "holding", "rack" to read. Image tokens never see the instruction (KV replaceable by a closed form).
- For the ACTION, language is a low-rank code of trained places: 256 contexts x 12 states, 3 factors hold 81 % (null 31 %): stove <-> cabinet,
  cheese/bowl <-> bottle, plate <-> rack. Object and destination add up: R2 .94 on left-out pairs (null < 0).
- No useful handle: left/right/up/down/forward (<= 1 cm, forward has the wrong sign), manner ("gently"), questions, "release it". The word "rack" is
  bound to the bottle: with the cheese in hand it moves the plan 3 cm, the rack is 25 cm away.
- A context added as extra key/value memory beside the instruction induces 63 % of its own plan (cross-attention layers only; `steerlib/wordmix.py`, offline).
- But the plans that trained-place sentences evoke are a LINEAR steering basis.

**How to read it (tool, minutes).** `tools/wordlab.py`: ~70 plans/s, any text on any saved observation. `outputs/an/{matrix,factor,hold,vocab}.py`, 1-3 min each.

**How to steer** (`steerlib/compass.py`; program `programs/candidates/compass_v4.py`).
1. Mix velocities in the flow: v = v(instr) + sum_k w_k (v(sentence_k) - v(instr)), K = 8 trained sentences of the same scene, flow steps 5-9 (93 % of the effect).
   The instruction stays; w = 0 is the frozen VLA.
2. Every 10 steps ask the VLA for its own plan under each sentence (one batch): J. Solve w (ridge) for the wanted motion of the next 10 steps, check 3 doses by
   look-ahead with the coming flow noise. Offline: +-3 cm commanded in x, y or z gives 1.8-3.1 cm, cross-talk < .25 cm. Total weight cap 8-14 (4 is too low).
3. Close the loop on a goal: here the cheese from the wrist camera (`steerlib/bluebox_wrist.py`), then the rack point from the VLA's own bottle runs.
4. GRIPPER: sentences hardly move it. (a) Keep it open while above the object: gripper target -1, weight 10. (b) Do not carry over the object's trained
   destination: there (above the bowl) the VLA opens the hand (17 of 346 commands, none past the bowl). Fly around. (c) To let go use the PLAN CLOCK:
   every plan contains the release ~20 steps ahead and replanning postpones it for ever; add +35 to the action tokens' position index
   (steps 5-9) and the first executed steps are that later part: the hand opens. A negative shift does nothing.

**Evidence.** libero_goal_task 9, frozen 0/10 development, 0/30 held-out. HELD-OUT: compass_v3 25/30, compass_v4 29/30.

| development episodes | program | success |
|---|---|---|
| 0-9 / 10-19 | compass_v4 (v3 + close only when low) | 10/10, 9/10 |
| 0-9 / 10-19 | compass_v3 | 9/10, 7/10 |
| 0-9 | CONTROL v3, opposite sign of all weights | 0/10 |
| 0-9 | CONTROL v3 / v4, same weights on shuffled sentences | 0/10, 0/10 |
| 0-9 | CONTROL v3 with 8 nonsense sentences and their own responses | 0/10 |
| 0-4 | CONTROL v4 with 8 direction sentences ("move left", ...) and their own responses | 0/5 |
| 0-9 | v3 without the plan clock | 6/10 |
| 0-9 | plain prompts, frozen VLA: each of the 8 sentences | 0/10 each |
| 0-9 | plain prompts in sequence (cheese-in-bowl until lifted, then bottle-on-rack) | 0/10 |

Offline on five other instructions of the scene: gain .86-.94 for +-3 cm, shuffled weights .07-.23.
**Cost.** 80 min to the submitted v3 (45 of them analysis without a simulator policy), ~60 simulated episodes.

**Limits.** One task and scene in closed loop. The goals come from a colour rule, a rack point (from the VLA's own trained runs, shifted 2-6 cm on two development
episodes) and way-points: the sentences are the actuator, not the knowledge of where to go. 8 extra forward passes per flow step (~2x-9x compute).
Sentences must have large handles in this scene: nonsense sentences, with their own measured responses, fail. The first grasp still misses in about 1 of 3.

**Might fit.** Other unseen pairings, moved objects, distractor scenes (instead of R03 knobs: no stored vectors, rebuilt at every step); the clock for any
VLA that replans early and never releases.

**Operator check (2026-12-21), starts 20-49, new seeds, 80 more steps after the first success.** First success 29/30; cheese still on the rack and hand open
at the end: **22/30**. Quote 22/30 for "placed and stays". Same weights on shuffled sentences: 0/30. The cause of the 7 late losses is not diagnosed.
**Prior art.** Mixing in another instruction's velocity is a baseline in Instruction Write-Back (2612.14234). Ours differs by solving weights over 8 sentences
at every replan from the model's own plans; do not claim the basic idea.
