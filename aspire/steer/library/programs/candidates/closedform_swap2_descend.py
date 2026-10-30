"""TRAINING-FREE layout fix (E71): a closed-form, minimum-norm edit of ONE matrix (action-expert L11 self_attn.v_proj, 320 x 320),
computed from the endpoint Jacobian on 49 observations of the internal teacher (dest_swap_kb, spatial_swap 2 dev eps 0-9) so that the
VLA's predicted endpoint moves like the knob lever's; applied as a composite (library/composites/swap2_L11v_closedform_v2.pt) +
the descend assist (z knob when the hand stalls after the transport). No gradient training. Dev unseen eps 10-19: 3/10 (edit alone
2/10; trained single-layer adapter 7/10; frozen 0/10)."""
import importlib.util
import os
from pathlib import Path

os.environ.setdefault("COMPOSITE", "swap2_L11v_closedform_v2"); os.environ.setdefault("ASSIST", "descend")
os.environ.setdefault("PLANCHECK", "0"); os.environ.setdefault("RA_ADAPTER", "none")
_spec = importlib.util.spec_from_file_location("adapter_ra_cf", Path(__file__).resolve().parent / "adapter_ra.py")
_m = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_m)
DESCRIPTION = "closed-form (training-free) edit of expert L11 v_proj + descend assist, spatial_swap 2"
N_ACTION_STEPS = 10
setup, program, on_step, on_end = _m.setup, _m.program, _m.on_step, _m.on_end
