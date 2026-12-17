# R04 · Gated knob controller with integral feedback (moved target object)

**Symptom.** The target (plate) is moved and the VLA places at its memorised spot.

**Discovery.**
- WHEN matters more than WHAT: the same lever always on gives 0/30, without feedback 0/30, gated on "holding" + integral feedback 18/30.
- Placing succeeds on CONTACT, so the bottleneck is the descent. The VLA plans the descent only within ~10 cm of its memorised
  place point (capture radius); three proprioception KV heads anchor it (E61, E121).
- Beyond the radius the knob moves the plan's end but the executed steps pull back. Executed-motion knobs break the stall.

**How to apply.**
1. At t=0, measure the target displacement from the image (`steerlib.scene.track`).
2. When the gripper is closed and lifted, add the transport knob vector at expert L0.
3. Near placing height, integrate `dose += 0.5 * (goal - hand)`.

**Reference code.** `programs/candidates/dest_swap_kb.py`, `directions/knobs_transport_L0.pt`.

**Evidence.** spatial_swap 2 held-out 18/30 vs 0/30; the 2x2 gating ablation is all 0/30 except gated + feedback.

**Limits.** Fails beyond ~10 cm without a stall breaker. For a durable fix, distil its successes (R05).
