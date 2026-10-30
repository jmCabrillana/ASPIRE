"""TRAINING-FREE layout fix (E71): a closed-form, minimum-norm edit of ONE matrix (action-expert L11 self_attn.v_proj, 320 x 320),
computed from the endpoint Jacobian on 18 observations of 3 successes of the internal teacher (dest_swap_kb, spatial_swap 5 dev eps 3, 6, 8) so that the
VLA's predicted endpoint moves like the knob lever's; applied as a composite (library/composites/swap5_L11v_closedform.pt) +
the descend assist (z knob when the hand stalls after the transport). No gradient training. (see JOURNAL E71c;
frozen 0/10). Dev unseen eps 10-19: 5/10."""
import importlib.util
import os
from pathlib import Path

os.environ.setdefault("COMPOSITE", "swap5_L11v_closedform"); os.environ.setdefault("ASSIST", "descend")
os.environ.setdefault("PLANCHECK", "0"); os.environ.setdefault("RA_ADAPTER", "none")
_spec = importlib.util.spec_from_file_location("adapter_ra_cf5", Path(__file__).resolve().parent / "adapter_ra.py")
_m = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_m)
DESCRIPTION = "closed-form (training-free) edit of expert L11 v_proj + descend assist, spatial_swap 5"
N_ACTION_STEPS = 10
setup, program, on_step, on_end = _m.setup, _m.program, _m.on_step, _m.on_end
