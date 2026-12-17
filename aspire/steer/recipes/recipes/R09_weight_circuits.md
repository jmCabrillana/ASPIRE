# R09 · Programmed weight circuits: appended units = WHEN gate x WHAT write (weight programming)

**Symptom.** You want a fix written directly into the weights, closed form where possible, that fires only when it should.

**Discovery.**
- SwiGLU expert MLPs can be GROWN: appended units leave the old function intact wherever they do not fire.
- A pair of units with opposite up rows and offset gates is a clipped ramp, so a circuit = (WHEN: a gate row, e.g. a logistic
  probe written in closed form) x (WHAT: a write vector, e.g. a knob column from R03).
- What the expert can read linearly (E118, E123): holding (AUC 0.97-0.99), hand x/y (R2 0.95-0.99) and "over the plate"
  (0.92-0.94) yes; plate position no. So circuits should gate on phase/contact signals, and positions must come from perception.
- Specificity must be written into the FIT, not only the gate: without a protect loss, a task path leaks on minimal pairs
  (+0.14 vs <= +0.03 with it).

**How to apply.** `steerlib/wcircuit.py` (`Circuit`, install via `module._modules`), `steerlib/taskpath.py`,
`tools/compile_taskpath.py`; entry `adapt_taskpath.py`; template `programs/templates/circuit_program.py`.

**Evidence.**
- Task path: 24 units (0.012% of weights) from one demo give 72% of the one-demo LoRA gain offline, 15/60 in sim, old tasks intact.
- A 2-unit descent circuit doubles the planned descent offline, but adds nothing in closed loop.

**Status.** The least mature recipe and the most open direction. See facts.md for what is readable where.
