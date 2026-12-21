# R18 · Self-contrast guidance (steer with the difference between two of the model's own predictions)

**Symptom.** An instruction with two steps, or with extra words, whose parts were trained but not this combination. The hand stalls in
step 1, or after step 1 falls back to the object of the trained sequence (here the bowl).

**How to recognise it.** Offline, hide words of the instruction (attention mask, positions closed up) and compare the planned path. If hiding
the unfamiliar words moves the plan the right way but too little, this card applies.

**Discovery.**
- Run the expert on the SAME observation with some of its own prefix tokens hidden, and extrapolate: `v = v(A) + w (v(A) - v(B))`.
  The plan moves almost linearly with w (up to about 4). Nothing foreign enters: no other text, no stored vector, no training.
- The right contrast is against the FULL own instruction. The usual contrast against no instruction opened the drawer 0/8.
- The hidden part is the steering axis. Words: which object or part. Agentview hidden: amplifies the reach (x, y), also low down.
  Wrist view hidden: the hand rises again, as if the step restarted. State hidden: x.
- Every weight vector can be tried in one batch before acting (`look`, exact to the coming action, about 0.4 s for 30). So a camera error
  can choose the weights: a feedback controller whose actuator is attention, not the action knobs of R03.
- "Which step" is mostly in the WRIST view: swapping only that view between before and after the opening gives 69% of the change of plan,
  state 14%, agentview 3% (5 episodes; the hand pose also differs). This shows context-driven behaviour, not a discrete step variable.

**How to apply (under 30 minutes).**
1. Per step choose view A = own instruction reduced to the words of that step; contrast views = full instruction, other clause, no agentview, no state.
2. Fixed w = 1 first (one line per step). Switch steps on what the robot senses: drawer dark in the agentview, box held (width, height).
3. Where precision matters add `look` + coordinate search over the weights, scored on the planned path against a camera estimate.
   Score the executed 10 steps as well as the end: the return part of a 50-step plan is never executed.
4. Find the step's narrow gate in the traces. Here: 1 cm of hand y at t=31 decides if the finger hooks the handle. One search at t=21: 20/20, 14/20 without.

**Code.** `steerlib/contrast.py` (guidance, look), `steerlib/bluebox.py` (box finder), `programs/candidates/selfcontrast_v4.py`.

**Evidence, libero_goal_task 3.** Held-out (ep 20-49): selfcontrast_v4 26/30, selfcontrast_v1 21/30, frozen 0/30.
Development 0-9, v4: drawer open 10/10, cheese lifted 9/10, inside 8/10; frozen 0/10, 0/10, 0/10.
Controls (development, same sizes): opposite sign 0/5 opened; same weights on the wrong views 0/5; hiding without contrast 2/5.
Opposite sign from the pick on: goes to the wine bottle, 0/3. From the carry on: takes the cheese to the bowl, 0/4 inside. Step-1 views kept: takes the bowl, 0/3.

**Limits.** One task. Goals (hook pose, drop point, clearance) come from trained rollouts, the box finder is a colour rule, thresholds were tuned on
episodes 0-19. Compared offline: choosing the starting noise moves the plan < 2 mm (no lever); hiding drawer patches does not retarget the pick.
Not compared: the R03 knobs on this task. Holding height and letting go compete (one episode never released).

**Might also fit.** Reworded instructions (hide the unseen words), wrong object of two in a scene, a step that must be restarted after a miss.

**Operator check (2026-12-21), starts 20-49, new seeds, 80 more steps after the first success.** First success 24/30; cheese still inside and hand open at the end: 24/30. Opposite sign, same starts: 0/30.
