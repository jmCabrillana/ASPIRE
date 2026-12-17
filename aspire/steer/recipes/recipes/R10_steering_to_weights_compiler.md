# R10 · Steering-to-weights compiler: turn a working steering program into appended neurons

**Symptom.** A steering program works but carries runtime code (gates, feedback loops). You want the controller inside the
weights: closed form, no training, no per-step logic.

**Discovery (operator, 17 Dec).** The gated feedback controller R04 compiles into 6 appended SwiGLU units in action-expert
layer 4:
- **lever:** `ramp(gate_on . x) * P @ delta`;
- **feedback:** `ramp(gate_fb . x) * K * (goal - read . x) * P[:, axis]`. A SwiGLU unit computes gate x linear, so
  "gate times error" is ONE unit pair: a proportional controller in the weights.

The gates and the hand readout are rows fitted to the program's own logged decisions on OTHER layouts. Code runs once at t=0
(perception of the plate offset), then nothing.

Surprising:
- Proportional control suffices where the program integrated; any gain from 1 to 3 works.
- Feedback is everything (1/20 without it).
- Layer 0, where the knobs live, is too weak to read from; layer 4 reads hand position to ~1 cm.
- A looser gate is better than a faithful one (14 vs 8/20).

**How to apply.**
1. Run the program with `--trace --save-obs` on development episodes of several layouts.
2. `compiler/collect_acts.py <layer>`: MLP inputs + labels from the program's logs.
3. `compiler/fit.py <layer>`: gate and readout rows, folded with a constant row, since the MLP has no biases. Check the
   held-out-layout AUC and readout error FIRST: compile only where the inputs are readable (~1 cm).
4. `compiler/offline.py`: compiled shift vs program shift per chunk.
5. `compiler/compiled_kb.py` (template): t=0 perception, `Circuit` units, `C.install(ctx)`.

**Evidence.** spatial_swap 2 held-out (layout not used in the fit): compiled 18/30, program 16/30, frozen 0/30.

**Limits.** Quantities that are not linearly readable (plate position) must stay in code. Tested on one program and one layout
so far.
