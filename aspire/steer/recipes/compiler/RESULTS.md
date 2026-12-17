# Steering-to-weights compiler (operator experiment, 17 Dec 2026)

Program compiled: `dest_swap_kb` (gated knob lever + integral feedback, moved plate, LIBERO-PRO spatial_swap).
Compiled form: 6 appended SwiGLU units in action-expert layer 4 (4,320 + 2 x 4,320 numbers), written in closed form:
- lever = ramp(gate_on . x) * P @ (delta);
- feedback = ramp(gate_fb . x) * K * (goal - read . x) * P[:, axis], a proportional controller.

gate_on / gate_fb / read are rows fitted (logistic / ridge) to the program's own logged decisions and the hand position, on
OTHER layouts (layout 2 held out). Code runs once at t=0: image tracking of the plate offset (not linearly readable inside the
network), then writes the numbers. No hooks, no per-step logic. Internal-only mode.

Readers on layout 2 (held out of the fit). Layer 0 was too weak to compile (hand 5 cm error, gate AUC 0.83); layer 4 was used:
- hand x/y: R2 0.98 / 0.91, median error 1.1 / 1.5 cm;
- gate_on: AUC 0.91;
- gate_fb: AUC 0.87.

Offline, the compiled lever reproduces the program's commanded shift within 0.5 cm (median), where the gate is right.

| layout 2 | dev 0-19 | held-out 20-49 |
|---|---|---|
| frozen | 0/20 | 0/30 |
| program (code: gating + integral feedback) | 13/20 | 16/30 |
| compiled, lever only (K=0), strict / loose gate | 1/20, 1/20 | |
| compiled, + proportional feedback K=1, strict gate | 8/20 | |
| compiled, + feedback K=1, loose gate (chosen before the sweep) | 14/20 | **18/30** (p < 1e-6 vs frozen; vs program n.s.) |
| compiled, + feedback K=2 / K=3, loose gate | 15/20, 15/20 | |

Findings:
1. A working steering controller can be moved entirely into the weights. The held-out score matches the program's (18 vs 16/30).
2. Feedback is the essential part (1/20 without it). A STATELESS proportional controller is enough, where the program used an
   integrator, and the gain is robust (K = 1-3).
3. The compiler needs a layer where the controller's inputs are linearly readable: hand position and "holding, lifted" at L4,
   not at L0. The plate position is not readable anywhere, so it stays in perception code.
4. The gate threshold matters: the looser gate (on in 93% of the program's on-chunks, 31% false positives late in episodes)
   beat the strict one (8 vs 14/20).

Files: collect_acts.py, fit.py, offline.py, compiled_kb.py, readers_L4.pt, queue.sh / queue2.sh, runs/.
