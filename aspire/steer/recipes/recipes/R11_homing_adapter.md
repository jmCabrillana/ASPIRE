# R11 · Homing adapter (robot starts in an unusual pose)
**Symptom.** Perturbed robot start pose (hand rotated 0.1-0.6 rad, moved 1-17 cm). The frozen VLA never corrects the wrist.
**Discovery.** An internal teacher DOES exist: servo the hand to the trained start pose (3-10 steps, proprioception only), then the
frozen VLA succeeds (22/24 dev). The homing is learnable by the VLA itself.
**How to apply.** 1. `tools/start_poses.py` for the trained start pose of the suite. 2. `tools/home_collect.py`: homing chunks from
dev variants' native starts + 3 action-made random starts each (107 variants, 1459 chunks, 6 min). 3. `tools/home_train.py`: LoRA
vlm+expert, q v o up down, rank 16, batch 16, 6 min. 4. Gate (proprio): on at t=1 if off-home, off once rot error < 0.1 rad, at
most 2 chunks; the frozen VLA does the rest.
**Reference code.** `programs/candidates/home_lora2.py`, adapter `home_s1`.
**Evidence.** plus_libero_goal robot held-out 36/40 vs 23/40 (p = 0.001), first verification. Dev 18/24. Operator repeat at a second start
state, same variants: 38/40 vs 18/40 (+20/-0).
**Cost to find.** 46 min to the verified result, 1 verification; earlier sessions had failed on this family for hours.
**Limits.** Home pose is per suite (position differs). No gain shown from "home then hold" labels (`home_s2b`). Other suites untested.
