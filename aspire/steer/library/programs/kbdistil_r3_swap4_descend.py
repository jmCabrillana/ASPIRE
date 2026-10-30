"""ROUND 3 of iterated self-distillation, spatial_swap 4: adapter kbdistil_r3_swap4_expert (400 steps on 14 self-generated successes in
dev eps 0-19: 6 teacher/round-1 + 8 from the verified round-2 program kbdistil_all_swap4_descend, 10/30 held-out) + the descend assist
(z knob when the hand stalls after the transport; adapter_ra.py ASSIST=descend PLANCHECK=0)."""
import importlib.util
import os
from pathlib import Path

os.environ.setdefault("ASSIST", "descend"); os.environ.setdefault("PLANCHECK", "0")
os.environ.setdefault("RA_ADAPTER", "kbdistil_r3_swap4_expert")
_spec = importlib.util.spec_from_file_location("adapter_ra_base", Path(__file__).resolve().parent / "adapter_ra.py")
_m = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_m)
DESCRIPTION = "round-3 self-distilled adapter (14 self-generated successes, spatial_swap 4) + descend assist"
N_ACTION_STEPS = 10
setup, program, on_step, on_end = _m.setup, _m.program, _m.on_step, _m.on_end
