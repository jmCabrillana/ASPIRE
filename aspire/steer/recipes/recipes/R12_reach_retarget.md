# R12 · Reach retargeting (the scene says one object, the instruction another)

**Symptom.** A trained scene with a new target object (LIBERO-PRO `*_task`). The frozen VLA ignores the noun and goes to the object
it was trained to pick in that scene, or to a point between the two.

**Mechanism.** Interchange of inputs (4 episodes, chunks 0-3): the early target follows the AGENTVIEW (scene -> memorised target);
the instruction moves it 1-2 cm, the wrist view ~0. From chunk 2-3 the proprio token anchors it. But the grasp skill is not tied
to the object or the place: brought over another object, the VLA descends, closes, lifts and carries to the basket. (With its true
state it also closes over bare floor when brought to a wrong spot, so closing is not proof of seeing the object.)
So only WHERE is wrong, and only the reach has to be steered.

**How to apply.**
1. Find the named object from the cameras: agentview template, then `steerlib/wristloc.locate` (pinhole wrist camera, template
   scaled by the hand height; ~5 mm spread; accept NCC > 0.65 within 8 cm of the agentview estimate). The agentview alone was 4 cm off.
2. Each chunk: knob `early_reach_L0` (R03) with x10, y10 = target - hand (clip 8 cm). Aim 3 cm ahead in x: the descent retracts.
3. Lift hold: z10 = -5 cm while z < 2.5 cm and the fingers are open. Without it the VLA closes and lifts together; 2/5 slips.
4. While holding and above 13 cm: knob `early_transport_L0` toward the trained place point, holding 19 cm height until over the basket.
   Without it the object is dropped on the near rim (0/3); started at 8 cm it pushes the basket away (3/5).
Optional: object frame (shift the proprio token by trained - live grasp point, mask the agentview, above 4 cm): ~90 vs ~130 steps.

**Reference code.** `programs/candidates/retarget_v3.py` (submitted), `retarget.py` (same code, documented), `retarget_ctl.py` (controls).

**Evidence (dev, libero_object_task 0; frozen 0/10).** v3 15/15; v3 without the object frame 10/10. Controls at the same gates and
gain: opposite direction 0/5, random directions of equal norm 0/10 (2 seeds), no reach knob 0/5 (lands 5-8 cm away).
**Held-out (ep 20-49, driver).** retarget_v3 29/30, its first version objframe_v1 25/30, frozen 0/30.
**Cost to find.** 37 min to the first submission, 102 min to the v3 result; ~110 dev episodes; no training.

**Limits.** One task and scene tested. Needs a template of the object (from its own training scene) and the trained place point.
With "butter" as the target, the agentview template was wrong in 4/5 episodes; in the fifth the butter was picked and put in the basket.
R03/R04 supply the knobs and the feedback idea; what is new is moving the PICK, the wrist localisation, and the lift hold.

**Operator check (2026-12-21).** Repeat with new seeds 30/30; opposite direction on the same 30: 0/30. UNCHANGED on object_task 1-9
(10 held-out episodes each): 24/90 vs frozen 3/90 (butter 10, alphabet soup 7 vs 3 frozen, milk 5, two at 1, four at 0). The object
search is off for some objects; for tall ones it is near the object and the pick still fails (cause not established).
