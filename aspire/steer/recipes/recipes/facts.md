# Mechanistic facts about smolvla_libero (reuse before experimenting)

- **Where the destination is decided.** In the LAST 3-5 of 10 flow-matching steps: instruction KV swap 94%, knob 83-96%,
  adapter 81%. Whether to descend has an earlier component (31% in the first 5).
- **Where the destination is read.** Re-read from the instruction's prefix KV by cross-attention (expert L11 among the largest).
  It is NOT in the expert MLP stream (patching L0/L4/L8 MLP outputs: 0%).
- **Success and the descent.** LIBERO "On" succeeds on contact, gripper closed. Placing is limited by the descent, gated within
  ~10 cm of the memorised point. Three proprio KV heads anchor it: expert L1 g3, L3 g1, g3. They are an anchor, not a failure
  feature, so removing them makes things worse.
- **Images versus proprio.** Images set the PHASE, not the place. The early reach bias is image-started, then committed through
  the VLA's own state.
- **The place memory is language-free once holding.** The empty instruction keeps 11.2 of 10-12 cm.
- **What can be read linearly from expert MLP input.**
  - holding, hand x/y and "over the plate": yes;
  - plate position, hand-to-plate vector: no.
- **Internal teacher rule (operator, s11 limit study).** Data-free repairs work when the frozen VLA already acts correctly under
  another accessible input (clean view, trained wording); they then give ~2x targeted edits. Corrected 2026-12-20:
  the teacher may also be a STATE the robot can move back to. Robot start pose looked teacherless (self-training and 157 human demos
  with a LoRA: n.s.), but 'servo home, then frozen VLA' succeeds 22/24 on dev and its homing distils into an adapter (R11).
