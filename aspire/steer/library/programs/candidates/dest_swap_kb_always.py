"""GATING ABLATION of dest_swap_kb (verified 18/30 on spatial_swap 2): identical program with the lever ALWAYS ON from the first chunk (also during the reach) at a FIXED dose (the feedback branch only runs in the gated mode). Compare with dest_swap_kb_fixeddose (gated, fixed dose) for WHEN, and dest_swap_kb (gated, feedback) for HOW STRONGLY. Paper target 2
(state-dependent control): held-out comparison of WHEN / HOW STRONGLY the internal lever acts. Dev (eps 10-19): see JOURNAL 23:55."""
import importlib.util
import os
from pathlib import Path

os.environ["GATE"] = "always"
_spec = importlib.util.spec_from_file_location("kb_base_always", Path(__file__).resolve().parent / "dest_swap_kb.py")
_m = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_m)
DESCRIPTION = "ablation of dest_swap_kb: lever always on from the first chunk, fixed dose"
N_ACTION_STEPS = 10
setup, program, on_step = _m.setup, _m.program, _m.on_step
