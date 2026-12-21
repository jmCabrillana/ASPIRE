# R17 · General reach-and-grasp servo (any known object, one program, no per-object constants)

**Symptom.** As R12 (the instruction names another object than the scene's trained one), but R12's program works for one object only.

**Why R12 failed on other objects** (three separate causes, each shown by an ablation or a trace)
1. *Wrong place.* R12 maps the agentview to the floor with the table-top camera: 2-5 cm off on the floor scenes. Its single template also picks
   wrong places, and its wrist localiser ignores object height. New positions alone, old program otherwise: tomato sauce 0/10 -> 3/3,
   salad dressing 0/10 -> 3/3; ketchup and orange juice still 0/3.
2. *Approach.* "Aim 3 cm ahead until 2 cm above the floor" never ends for an object grasped at 10 cm: the hand lands on it and presses.
   Left to itself, the VLA also goes on down past the trained grasp height of tall objects and is pushed off sideways.
3. *Carry height.* A fixed 19 cm is too low for a carton hanging 10 cm below the hand: it lands on the basket.

**How it works** (`programs/candidates/general_reach.py`, replan every 10 steps)
- Finder (`steerlib/floorfind.py`): ten objects x several views (harvested from the ten trained scenes by the finder itself, `tools/build_views.py`)
  compete for every place, template scale set by the calibrated floor camera (`steerlib/floorcam.py`). Trained grasp point minus the template's floor
  point gives the grasp offset. 60/60 objects within 3 px with leave-one-scene-out and leave-one-place-out views.
- Finger axis: the object's midline in the wrist view (`steerlib/wristcam.py`).
- Height: the trained grasp height from the object's reference; carry height = that + 16.5 cm (at least 21).
- Actuation: `early_*_L0` knobs (R03). Each chunk: read the VLA's own next 10 steps, add only the missing motion; one action unit moves the hand
  1.0-1.2 cm (not 0.95) plus coasting from the last 3 steps (without this the hand overshoots 1.5-2 cm and lands on can rims).
- Phases: above -> down only when aligned -> gripper knob -> lift -> carry -> release; pushed off, stalled or empty: rise, look again, retry (2 cm lower after an empty close).

**Evidence, ablations, limits:** see DONE.md of the discovery run (development only; no held-out result yet).

**Operator test (2026-12-21), rules fixed beforehand, starts 30-39.** Five object_task tasks its agent never touched: 50/50 (retarget_v3 26/50, all five solved). Five
development tasks 50/50. Object_swap, never touched: 100/100. New places and scenes, NOT new objects: all ten were practised in their trained scenes.
It commands position, height and gripper, so it is a guided controller acting through the VLA rather than a light nudge.
