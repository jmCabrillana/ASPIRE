# R01 · Paired-view distillation adapter + image gate (camera viewpoint, sensor noise)

**Symptom.** The scene and task are trained, but the image differs: moved camera, noise or blur. The frozen VLA fails, mostly on
far views (scene at ~0.45-0.6 of its trained size).

**Discovery (surprising, costly).** Every LIBERO-Plus variant of a task starts from the identical scene at episode 0, and physics
does not depend on the camera. So replaying a clean episode's executed actions inside a camera variant visits the SAME states:
exact (moved-view frame, clean frame) pairs at every chunk, with no simulator state used by the program. The frozen VLA on the
clean twin is an internal teacher. Synthetic warps, the obvious first try, close only ~1/6 of the gap on real pairs and gave no
held-out lift. Session 11 spent ~2 h and 3 verified attempts (far-view KD 22/40 n.s., first pairs 27/40, then 30/40).
Plain LoRA on the same data size and gate: 20/40 and 15/40. The recipe, not adapter capacity, makes the difference.

**How to apply.**
1. Collect clean-view episodes for EVERY task (task coverage mattered most: object camera 20/40 -> 28/40).
2. Replay them inside 2-4 perturbed dev variants per task: `tools/replay_prog.py` (dev-only, `REPLAY_SRC` globs).
3. `tools/kd_train.py --pairs <replays> --pair-src <clean eps> --where vision,vlm --rank 16 --steps 5000` (+ synthetic views,
   ~30% anchors).
4. Gate at t=0 with an image check, attach for the episode and detach in `on_end`.
5. Optional: replay the adapted VLA's own episodes back in clean variants (on-policy pairs) and retrain.

**Reference code.** `programs/candidates/plus_cam_pair2.py` (camera), `plus_noise_pair.py` (noise); adapters `kd_pair_s4`,
`kd_noisepair_s1`; gates `steerlib.viewcheck.moved_any_suite`, `steerlib.imgq.degraded`.

**Evidence (held-out, 40 variants).**
- spatial camera 30 vs 18;
- object camera 28 vs 13;
- spatial noise 29 vs 19 (found on the first tested attempt by reusing this recipe);
- second start state: 28 vs 11 and 26 vs 12;
- with the language entry (R02) on reworded + moved-camera variants: 10 vs 3.

**Limits.** No gain on libero_10 camera (pair data for 2/10 tasks). The gate matters little (always-on is similar); keep it
for safety. Rank 1 already gets most of the gain: the edit is low-dimensional.
