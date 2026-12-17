# R05 · Self-distillation: turn any steering controller into an adapter

**Symptom.** A steering program sometimes succeeds but is slow, fragile or needs runtime logic.

**Discovery (surprising).**
- A LoRA trained on the controller's OWN successes (the VLA's actions, only the destination steered) beats the controller:
  6 successes give 28/30 vs 18/30.
- ONE success suffices: 16/30 and 19/30 held-out.
- Iterating on the students' own successes keeps improving: 13 -> 18/30.
- Distillability depends on how close the teacher's actions are to the policy's: controller data 9/10, scripted-carry hybrid data 2/10
  (frozen-VLA loss 0.58 vs 1.07).
- A minimal adapter on ONE layer (expert L11 q/v, 18.6k params, the destination-reading cross-attention) gets 17/30.
- Even a teacher that is itself poor on held-out (stall breaker, 1/30) can seed students that reach 19/30 after 3 rounds.

**How to apply.** Run the steering program on dev episodes, keep successes, then `tools/distil.py` or
`tools/kd_train.py --teacher self` (expert q/v rank 8, ~300 steps, ~25 s). Attach with the real instruction.

**Reference code.** `programs/candidates/kbdistil_swap2.py`, adapter `kbdistil_swap2_expert`.

**Limits.** Needs a teacher that sometimes succeeds. Do NOT sum two adapters that encode the same correction: the merged composite
overshoots (1/10). Without an internal teacher, self-training on the frozen VLA's own successes does not help: robot start
poses 29 vs 26/60.
