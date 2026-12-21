# PLAYBOOK: start here (one page)

This library keeps only REUSABLE discoveries about steering and weight-programming this VLA (smolvla_libero): each one was
verified held-out and was costly or surprising to find. Read the matching recipe card in `recipes/`, adapt its reference code,
verify. `recipes/facts.md` says how the network works; `recipes/negatives.md` says what not to retry. Everything else (old
programs, notebooks, task-specific variants) is in `archive/`: open it only to trace the history of a card.

Rule: programs may change weights, activations and routing only. The instruction and images reach the VLA unchanged, and the
weights are restored after every episode (enforced).

**First read `MODES.md`**: run the repairability check, then choose repair mode, discovery mode, or stop.

## Symptom -> recipe

| the frozen VLA fails because... | try first | evidence (held-out vs frozen) |
|---|---|---|
| the camera moved / image noisy or blurred | **R01** paired-view distillation + image gate | 30/40 vs 18, 28 vs 13, noise 29 vs 19 |
| the instruction is reworded | **R02** language KD adapter, gated on unseen bigrams | 29/40 vs 6 |
| one unknown word | **R07** rank-one word edit (closed form, 1 s) | 29/30 vs 1 |
| the target object moved (one layout) | **R04** gated knob controller + feedback, then **R05** distil it | 18/30 -> 28/30 vs 0 |
| many moved layouts, no task id | **R06** place-memory bank | 129/240 vs ~1 (re-verify internal-only) |
| a new task from one demo, without forgetting | **R08** routed adapter, or **R09** task-path circuit | 33/60 vs 1, known tasks kept |
| you need to move where/how it acts | **R03** eight closed-form action knobs | gain 0.86-1.10, unseen tasks |
| a steering program works and you want it inside the weights | **R10** compile it into appended neurons (gate x error = P-controller) | 18/30 vs program 16, frozen 0 |
| a steering program works only sometimes | **R05** self-distillation (1 success can suffice) | 16-19/30 from 1 success |
| the robot starts in an unusual pose | **R11** homing adapter: distil 'go back to the trained pose', then switch off | 36/40 vs 23; second start 38 vs 18 (goal suite) |
| asked for another object than the scene's trained one | **R12** steer the reach to the object found in the cameras | 29/30 vs 0; repeat 30/30; 4 other objects partly |
| the object to pick has moved | **R13** set the reach from where the wrist camera should see it | 25/30 vs 0; repeat 24/30 |
| a new pairing of known skills (object x destination) | **R14** read the destination word as a trained partner until the lift, then servo | 26/30 vs 0; repeat 26/30, but released only 17/30 |
| right direction but stops short: a new wording read as a weak version of a trained one | **R15** amplify the words (guidance); to undo a turn, also mirror that channel | 30/30 vs 7; real undo 27/30 vs 0 |
| does the trained neighbour instead (next drawer, next slot) | **R16** let it plan under ~10 internally shifted scenes, keep the plan nearest the wanted path | 30/30 vs 1; repeat 27/30; one task |
| any known object, anywhere on the floor scene | **R17** general reach (try it before R12/R13) | 50/50 on unseen tasks; object_swap 100/100 vs 0/100 |
| two steps in a row, or extra words confuse it | **R18** mix the VLA's own predictions with parts of its input hidden | 26/30 vs 0; repeat 24/30, all released |
| the hand closes BETWEEN two places: picture and sentence recall different ones | **R19** diagnose with a scenes x instructions grid, then mute the picture vote and double the sentence vote, early replans only | 24/30 vs 0; repeat 27/30; no transfer (5/90 vs 7/90) |
| known object and place, never together; you want to move the hand without stored vectors | **R20** mix the plans of 8 trained sentences, weights re-solved every 10 steps; plan clock to let go | 29/30 vs 0, but 22/30 stay on the rack; one task |

## Composition rules (each found the hard way)
1. A gate must match what the entry encodes. A transport lever must be gated on holding (always on: 0/30). A layout adapter on
   its own task must stay on. A foreign place memory must switch on only after the grasp.
2. Knobs (R03) add to adapters. Two adapters encoding the SAME correction must not be summed (overshoot).
3. Image and language adapters combine (R01 + R02 on reworded + moved-camera variants: 10 vs 3).
4. First ask whether an internal teacher exists: an input, or a short corrective movement, after which the frozen VLA already succeeds.
   Stop only if neither does (MODES.md).

## Adding to the library (end of every session)
- A new entry needs held-out verification AND one of: reusable beyond its task, or a surprising mechanism that took real
  investigation. A task-specific variant of an existing card goes INTO that card (one line), not as a new file.
- Record the cost to discover (lab minutes, sim episodes) and the negatives, so the next session skips them.
- Keep at most ~12 cards; merge or archive before adding.
