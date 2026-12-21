# R14 · Slot bridge + look-ahead servo (a new pairing of a known object and a known destination)

**Symptom.** "Put X on Y" where X and Y were each trained, never together. The hand picks the WRONG object: the one trained with Y.

**Discovery.**
- The destination word picks the object. Goal scene, 7/7 unseen pairs: the planned reach goes to the bowl, whatever object is named.
- One token is enough to undo it. Give the destination token the key/values of a destination that WAS trained with X ("rack" for
  the wine bottle), only where the action expert cross-attends to the instruction (odd layers): 7/7 reach for the named object
  (2.6 cm from its trained reach, 6.4 before). Self-attention layers: no effect. A word never trained with X ("basket"): 5.2 cm.
- The mirror failure follows. With the bottle in hand, the hand parks at the bottle's own destination (cabinet). Here the word is not
  enough: object word, images and wrist tilt all recall it. So the carry needs a controller, not another bridge.

**How to apply.**
1. Until the lift: `bridge.specs(ctx)["reach"]` in a `kvroute.Router` (partner word looked up in the trained instructions).
2. After the lift: `servo.Servo.command` at every 10-step replan: wanted displacement = goal from the t=0 image minus the hand; keep
   the grasp orientation; descend within 2 cm. LOOK-AHEAD: predict the VLA's chunk for ~7 knob doses with the flow noise of the coming
   call, keep the best, twice. A single blind dose overshoots up to 2x and oscillates (1/3 dev against 6/6).
3. Empty fingers (< 0.4 cm) after a lift: servo back to the own pre-grasp pose and retry.
Not worth adding: a pick guard (x-knob dose when the planned reach is off) and a 2 cm search circle. 12/12 on development, no held-out gain.

**Code.** `programs/candidates/bridge_servo.py` (verified, partner word written by hand), `bridge_auto.py` (partner looked up, dev only),
`bridge_guard.py` (with guard and search); `steerlib/{bridge,kvroute,servo,look}.py`.

**Evidence.** goal_task 8. Held-out: bridge_servo 26/30, bridge_guard 24/30, frozen 0/30. Development in the table.

| dev episodes | program | success |
|---|---|---|
| 0-4 | frozen | 0/5 |
| 0-5 | bridge + servo | 6/6 |
| 6-12 | same, partner looked up | 5/7 |
| 0-5, 8, 12-16 | + guard and search (8 and 12 used to design them) | 12/12 |
| 0-4 | CONTROL bridge in self-attention layers | 0/5 |
| 0-4 | CONTROL servo with opposite sign | 0/5 |
| 0-5 | bridge off | 1/6 |
| 0-5 | servo off | 0/6 (bottle lifted 5/6) |

**Cost.** About 55 min to the first submission, ~10 min of offline probes, ~20 sim episodes.

**Limits.** Simulated on one task; the other pairs are offline only. The plate and bottle finders are colour rules for this scene. The place is
driven by the servo: the VLA supplies the motor code, not the knowledge of where to go. Single-token destination nouns only.

**Operator check (2026-12-21).** Repeat 26/30; no word edit 0/30; opposite servo sign 0/30. The carry path is set by a controller and
realised through activations; the program is written for "bottle" + plate.
**Release check (2026-12-21), 80 more steps after the first success.** First success 25/30, still true at the end 20/30, bottle released on the plate 17/30. The benchmark counts
a bottle held on the plate: quote 17/30 for "placed and released".
