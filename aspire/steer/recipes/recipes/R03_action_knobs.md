# R03 · Eight closed-form action knobs at expert layer 0

**Symptom.** You need to move WHERE or HOW the VLA acts (endpoint, rotation, gripper, speed) without training.

**Discovery (surprising).** Adding a vector to action-expert layer 0's MLP output changes 8 features of the predicted chunk
linearly and almost independently. The features are endpoint x/y/z, rx/ry/rz, gripper and speed. The Jacobian is shared across
observations (cos 0.9), so its pseudo-inverse gives knobs with gain 0.86-1.10 on UNSEEN tasks and cross-talk < 0.1 (E42).
- The knobs are dense (~256 of 2048 neurons for 90%). Single-neuron steering is the wrong tool: the "gripper neuron" moves the
  arm 22-25 cm, while the gripper knob moves it 0.6 cm.
- Knobs on the executed first 10 steps also exist (E49).
- Knobs add to LoRA adapters (additivity error < 10%).

Found over sessions 2-3: site sweep, gradient search, then the Jacobian view (~1 GPU min per layer, no training).

**How to apply.** `steerlib/knobs.py` (load / vector / install / predict / build); directions `knobs_{reach,transport,prerelease}_L{0,4,8}.pt`
(L0 cleanest). Rebuild for a new VLA: Jacobian of the 8 chunk features w.r.t. the layer output on ~40-60 observations, then pinv.

**Evidence.** Offline gain 0.86-1.10 on unseen tasks and scenes. Used in closed loop by R04, R06.

**Limits.** The knobs override the plan at the END of denoising (last 3-5 flow steps carry 83-96%); they do not rewrite the plan.
Beyond ~10 cm from the memorised point the executed motion pulls back (see R04).
