"""ADAPTER (where) x DESCEND ASSIST (when) for spatial_swap 4: the self-distilled adapter kbdistil_all_swap4_expert (6 self-generated
successes, dev eps 0-19) + the E42 z knob (endpoint -8 cm) fired when the hand has stalled for 2 chunks after the transport while
holding (adapter_ra.py, ASSIST=descend, PLANCHECK=0). LIBERO's success fires on contact of the HELD bowl with the plate (E54), so
the hover 4-6 cm above the plate is the failure mode the assist removes. Dev (round-2 adapter, unseen eps 10-19): 4/10 vs adapter
alone 0/10 and release assist 2/10."""
import importlib.util
import os
from pathlib import Path

os.environ.setdefault("ASSIST", "descend"); os.environ.setdefault("PLANCHECK", "0")
os.environ.setdefault("RA_ADAPTER", "kbdistil_all_swap4_expert")
_spec = importlib.util.spec_from_file_location("adapter_ra_base", Path(__file__).resolve().parent / "adapter_ra.py")
_m = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_m)
DESCRIPTION = "self-distilled adapter (spatial_swap 4) + descend assist (z knob when stalled after the transport)"
N_ACTION_STEPS = 10
setup, program, on_step, on_end = _m.setup, _m.program, _m.on_step, _m.on_end
