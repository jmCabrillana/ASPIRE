# What did not work (do not repeat without a new idea)

**Camera, noise and robot pose**
- Synthetic-only view KD (`plus_cam_kd`), self-distilled camera successes (`plus_cam_sd`), attention damping: no lift.
- Robot start pose (these attempts failed; R11 works, because it teaches only the way back, not the whole task):
  - self-distilled own successes: 20/40 vs 24/40;
  - operator: 157 human demos with a LoRA give 33 vs 26/60, n.s.

**Composing and editing adapters**
- Merged composite of two adapters encoding the same correction: overshoot, 1/10.
- Training-free imitation edit of one matrix (E85): 1/10.
- Chained curriculum from unsuccessful carries: 0/10.

**Probes and offline metrics**
- Linear plate probe (E74).
- Programming plate POSITION through attention heads: ~11 cm error at best.
- The offline endpoint metric does not predict sim success for pooled adapters (E98).

**Circuits and controllers**
- Re-anchoring proprio heads bends the carry 6-10 cm, then saturates (0/10).
- 2-unit descent circuit in closed loop: no gain.
- Phase-switched composition of foreign adapters: the object is dropped.

**Harness quirk.** ~1/10 of spatial non-language variants get the truncated instruction "pick up the black bowl from"; they always
fail. Do not train on them.
