"""Spot B with a TRAINING-FREE place memory: place_bank5 with PLACE_B = cf:B_cf_imit (E85: closed-form 3-step Gauss-Newton edit of
expert L11 v_proj imitating the executed motion of 3 successes of the adapter-free controller xb_early; same data as pmB1),
phase-gated + lever + stall breaker. Wrapper."""
import os
from pathlib import Path
os.environ["PLACE_B"] = "cf:B_cf_imit"
exec(compile((Path(__file__).parent / "place_bank5.py").read_text(), str(Path(__file__).parent / "place_bank5.py"), "exec"))
