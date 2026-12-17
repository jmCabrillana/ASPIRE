# R06 · Place memories retrieved from the VLA's own vision features (many moved layouts, one program)

**Symptom.** Many layouts with moved targets; no task id at test time.

**Discovery.**
- A layout adapter (R05) is a reusable PLACE MEMORY for another layout with the same destination, but only if switched on AFTER
  the grasp: it carries a layout-specific carry-height plan that drops a foreign pick (E72, E77).
- The right memory can be found with no task id from the policy's own SigLIP patch features at stored plate pixels: 82/82 frames
  correct (E73b), plus a scene gate (E79b).

**How to apply.** Scene gate, then plate spot from feature keys, then a known-layout adapter, or a phase-gated place memory +
knob lever (R04) + stall breaker. Grow memories from use with contrastive keys.

**Reference code.** `programs/candidates/place_bank8.py` (+ `place_bank7`, `place_bank`, `adapter_pg`), `xs8_pg.py`, adapters `pmB2`, `pmB3`, `pmC1`.

**Evidence.** One program on 8 moved layouts: 129/240 vs ~1/240 frozen; trained layouts unharmed.

**Caution (internal-only).** The verified program also used a counterfactual-image reach (`cf_reach`, spot C) and a scripted
fallback (`carry_handback4`). Both are input/action edits that internal-only mode forbids. Re-verify with `CF=0` and no fallback
before relying on the number.
