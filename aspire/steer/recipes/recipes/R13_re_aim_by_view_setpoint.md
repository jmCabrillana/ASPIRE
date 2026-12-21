# R13 · Re-aim the reach: velocity knob + trained-view set-point (moved pick object)

**Symptom.** The object to pick has moved (here 13-19 cm). The VLA grasps at the trained place, then carries on as if nothing happened.

**Discovery.**
- The reach is a stereotyped trajectory, not a servo to a place. Giving the network another hand position (state token and both images)
  moves its planned grasp point by only 0.16 (y) to 0.42 (x) cm per cm, spread over state, agentview and wrist. So "shift the believed hand
  position" (frame shift on the state token) stalls about halfway; it is also unnecessary (S=0 5/5, S=1 3/5).
- The `early_reach_L0` knob is a planar velocity bias: +3 cm commanded = +3 cm per 10 steps, descent changed < 0.2 cm, closing time <= 0.5 step.
  Where to go and the descend/close/lift schedule are separate channels: steer the first every 10 steps and the VLA does the rest.
- The set-point must come from the WRIST view: "the hand position at which the object would look as it did in the trained successes at this height".
  The agentview estimate is about 4 cm off here (0/5 with it alone).

**How to apply** (`programs/candidates/selfnewton_v3.py`, replan every 10 steps, no training):
1. t=0: find the object in the agentview (`objid.locate_competitive`), rough goal = trained pick + offset.
2. Each chunk while the gripper is open: `wrist_est` (templates of the trained wrist views, score > 0.66), goal = median of the last 5.
3. Add `knobs.vector(early_reach_L0, x10, y10)` so that the next 10 steps end at the goal. During the last 13 cm of descent move the goal 3.5 cm
   toward the robot (shallower grasps slip off the can).
4. GATE: off when the gripper closes. While holding, the same with `early_transport_L0` towards the trained place and the trained carry height.
5. Gripper counts as holding if still open by > 0.2 cm after 8 closing steps. Stalled 3 chunks on the place: gripper knob -1.5.

**Evidence.** libero_object_swap 0 HELD-OUT: selfnewton_v1 25/30, selfnewton_v3 24/30, frozen 0/30. Development 10-19: v3 9/10.
Controls at the same size: random direction 0/10, opposite sign 0/10 (v2 and v3), reach controller not switched off after the grasp 0/5.
Ablation: subtracting the VLA's own predicted motion first (2 Newton steps) is NOT needed: 13/15 without it (dev 0-4, 10-19; v3 9/10 on 10-19): set SELF=0, IT=1 in `reframe.py`.

**Limits.** One task and one layout (initial states are nearly identical). Needs a trained view of the object. DROP, PX, HZ were tuned on this task.
**Cost.** ~95 min, ~100 development episodes.

**Operator check (2026-12-21).** Repeat 24/30; opposite sign 0/30. UNCHANGED on object_swap 1-9: 25/90 vs 0/90 (tomato sauce 10,
orange juice 9, bbq 3, salad 2, cream cheese 1, others 0).
