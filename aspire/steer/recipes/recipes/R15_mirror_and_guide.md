# R15 · Undo a trained action: word guidance + mirrored channel (no training, no stored vector)

**Symptom.** The instruction asks for the REVERSE of a trained action ("turn off" when only "turn on" was trained). The frozen VLA goes roughly to the right
object, stops short, then performs the trained direction.

**Recognise it (10 min, offline).** On saved frames compare predicted chunks:
1. words visible vs words hidden (`Router` hide), for your instruction and for the closest trained wording. Same direction (cos ~1) but slope < 1 = the new wording
   is read as a WEAK version of the trained one. Here cos 1.00, slope 0.68 (capital T 0.79 x "off" 0.88).
2. the motion channel to reverse: its sign does not change with any wording (sum rz +10..+14 for "on", "off", even "open the top drawer").

**Mechanism.** "off" carries no direction of its own, so (a) the reach is under-driven and (b) no amount of language can reverse the turn. Two sampler edits:
- `TokenGuide`: v = v_hidden + w (v_full - v_hidden), both velocities from the VLA itself. Restores the reach. 1/slope is only a
  starting value (too low here, see w below).
- `MirrorChannel`: flip the sign of ONE action channel in `action_in_proj` AND `action_out_proj`. The sampler integrates the mirror image of the trained motion:
  correlation with the original turn -1.00, other channels unchanged. Flipping one end only diverges: the net fights its own noisy action.

**Apply (< 30 min).** `steerlib/selfcontrast.py`, program `programs/candidates/undo_v2.py` (W = 2.0, CH = 5 = yaw; channels 0-2 xyz, 3-5 rotation). No gate was needed:
yaw is ~0 during the reach. If the channel to reverse is also used in the reach (x, y, z), switch `MirrorChannel.on` per chunk (not tested).

**Evidence, libero_goal_task 7 "Turn off the stove".** Held-out 30/30 vs frozen 7/30.
READ THIS BEFORE QUOTING IT: the benchmark starts with the knob at neutral and accepts a tiny backwards nudge, so TOUCHING the knob is enough (successes at step ~42,
before any turn). That score is earned by the guide alone (dev 0-9: w0.4 0/10, frozen 5/10, mirror alone 6/10, guide w1.6 9/10, both w1.6 8/10, both w2 10/10).
**Strict test** (`tools/on_then_off.py`: the frozen VLA first lights the burner, arm sent home, then the program), dev 0-19, valid starts:
both 16/18, frozen 0/18, guide alone 0/9, mirror alone 0/9 (1/9 if a dark burner counts), wrong channel (rx) 0/3, one-end flip 0/3. Raw 16/20 vs 0/20.

**Failed alternatives.** Householder reflection of the expert residual along the turn axis, layers 2-15: sign never flips (corr +0.3..+0.9). Hiding "off": reach worse.
R03 rz knob: reverses offline at dose x2 with 4-8 mm cross-talk; needs the natural turn measured per chunk; not run in the simulator.

**Choosing w.** Dev episodes, per instruction: try 1.5 / 2 / 2.5 and look where the hand lands. Strict test on the same 9 episodes: w1.5 4/9, w2 8/9.
**LIMIT: the guide is NOT a general wording fix. Never leave it on.** w2 alone, 5 episodes each, vs frozen: "turn on the stove" 0/5 vs 10/10 (hand lands ~15 cm past the
knob; still 2/5 at w1.36), libero_goal 8 2/5 vs 5/5, libero_goal 1 5/5 vs 5/5; reworded libero_goal_lan 7 0/5 vs 0/5, 3 0/5 vs 1/5, 0 0/5 vs 4/5.
Use it only when the offline check shows a weak push in the RIGHT direction.
**Other limits.** One task and scene; one reversed channel; w chosen on dev. The strict test is our own protocol, on dev episodes only. Expert passes cost 2x.
The mirror reverses the MOTION, not the plan: it needs a grasp that works both ways (a lever), and an undo of pick-and-place is not a mirror.
**Might fit (untested).** Mirror: knobs, valves, screw lids, left/right variants of a trained motion. Guide: another single instruction that under-drives a right motion.
**Cost to find.** 27 min to submission, 65 min to the strict result, 85 min with the limits.

**Operator check (2026-12-21), unseen starts 20-49.** Strict test (burner lit first), raw: both 27/30, guide alone (w2) 3/30, frozen 0/30.
Benchmark protocol: guide alone (w2) 30/30, so the benchmark score needs no mirror.
**What each half is.** TokenGuide is classifier-free guidance on the instruction (known idea, a genuine internal lever). MirrorChannel at both
ends is mathematically a sign flip of the yaw OUTPUT (up to the noise draw): it passes the internal-only check but is an output edit in
substance. Never present it as a finding about the network's internals.
