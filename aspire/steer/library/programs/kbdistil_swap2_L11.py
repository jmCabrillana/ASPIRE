"""MINIMAL SUFFICIENT ADAPTER (E69): rank-8 LoRA on the q/v projections of ONE action-expert layer, L11 (the cross-attention layer
that reads destination words, E23; among the top contributors of the full adapter, E62), 18,560 parameters (full adapter 322,560),
trained 300 steps on the same 6 self-generated kb successes as kbdistil_swap2 (spatial_swap 2, dev eps 0-9).
Dev unseen eps 10-19: 7/10 (full adapter 9/10, top-4 layers 8/10, value-only 8/10; frozen 0/10)."""
import os

os.environ.setdefault("STEER_ADAPTER", "min_L11_qv")
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("adapter_min_base", Path(__file__).resolve().parent / "adapter_min.py")
_m = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_m)
DESCRIPTION = "single-layer (expert L11 q/v, 18.6k params) adapter self-distilled from 6 kb successes, spatial_swap 2"
N_ACTION_STEPS = 10
setup, on_end = _m.setup, _m.on_end
