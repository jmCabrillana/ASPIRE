# Library index

| path | what |
|---|---|
| `steerlib/` | reusable Python (indexed in `steerlib/README.md`) |
| `knowledge/language.md` | how the policy reads instructions; why paraphrases fail (lexical); what fixes it |
| `knowledge/swap.md` | swapped layouts: memorised targets, what is and is not a lever, image-only perception |
| `knowledge/agentview_P.npy`, `agentview_H.npy` | failed self-calibrations (kept for the record; scene.py uses the camera model) |
| `references/` | trained-layout references for swap programs (tools/make_reference.py) |
| `programs/candidates/auto.py` | ENTRY POINT for a new task: canon_v16 for *_lan, carry_handback4 for *_swap (see knowledge/recipes.md) |
| `programs/candidates/` | programs: `canon_rewrite.py` (v2), `canon_v5/6/7.py`, `virtual_frame.py` (failed), `carry_to_target.py`; `programs/probes/` feasibility probes (not candidates) |
| `notes/SUMMARY.md` | state of the research: verified results, mechanisms, rules (read first) |
| `notes/JOURNAL.md` | lab notebook (chronological) |
| `knowledge/recipes.md` | what to try first on a new target, in order, with evidence |
| `knowledge/network_map.md` | map of the network: what lives where, with evidence |
| `edits/` | stored lexical weight edits (learned facts) + facts.json |
| `adapters/` | LoRA adapters distilled from self-generated successes (+ json with sample efficiency) |
| `notes/lab/` | offline lab experiments (e01..), instruction lists, canon outputs |
| `tools/` | `simq.sh` (simulator queue, 2 parallel), `lm_probe.py`, `canon_tune.py` + `canon_devset.json`, `frames.py`, `calib*.py`, `make_reference.py` |
| `INDEX.md` | held-out verification results (written by the driver) |
| `knowledge/discoveries.md` | discovery ledger: every intervention, the experiment that found it, method, data, cost, seed or not |
| `notes/panel.md` + `tools/panel.py` | fixed 16-task development panel scored per library version (curve version -> success) |
| `directions/` | learned motion levers (session 2): `dest_expert0_y8.pt` (E37 vector), `dest_iface_L0.pt` (E39), `dest_pinv_L{0,4,8}.pt` (E40 closed-form destination interface), `reach_pinv_L0.pt` (E41) |
| `programs/candidates/dest_swap_fb.py` | internal swap controller: VLA does all motion, program feeds the tracked offset into the E40 interface + integral feedback |
| `programs/candidates/open_then_place.py` | skill composition for 'open X and put Y in it' (goal_lan 3; unsolved, see recipes) |
| `steerlib/levers.py` | minimal sufficient intervention: sparse (L1) gradient search over MLP neurons; per-chunk dose knob for programs |
| `steerlib/knobs.py` | session 3: closed-form action knobs (E42/E49): load, vector, install, predict (extra forward pass), features, build |
| `directions/knobs_*_L*.pt`, `early_*_L0.pt`, `clock_L0.pt` | E42 8-knob interfaces per phase/layer, E49 executed-motion knobs, E48 clock (negative: bistable) |
| `adapters/kbdistil_*`, `vdistil_swap7_expert`, `adapters/registry.json`, `adapters/bank_keys.pt` | self-distilled swap adapters (E50/E51), the verified ones used by auto.py, retrieval keys for swap_bank.py |
| `composites/swap2_swap5_merged.pt` | E59 merged-adapter composite (negative in closed loop) |
| `programs/candidates/dest_swap_kb.py`, `kbdistil_swap2.py`, `kbdistil_all_swap5.py`, `kbdistil_all_swap4_descend.py`, `adapter_ra.py`, `swap_bank.py` | session 3 swap programs (verified ones: see notes/SUMMARY.md); full list in steerlib/README.md |
| `knowledge/action_expert.md` | session 3 synthesis: the action expert's linear control interface, when in the flow the plan is set, the descent gate, what self-distilled adapters learn |
| `notes/libero_*__*.md`, `notes/libero_goal_swap.md` | per-target notes (session 3): results per program, mechanism, what failed |
| `notes/curve.md` + `tools/curve.py` | held-out learning curve from INDEX.md |
