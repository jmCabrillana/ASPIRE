"""TRAINING-FREE pipeline for a new layout: closed-form edit swap2_L11v_closedform_v2 (E71, phase-gated) + feedback lever toward the
plate found by the place-memory keys (E76) + descend assist. No adapter, no gradient training. Wrapper around cf_pg.py."""
import os
from pathlib import Path
os.environ["RA_ADAPTER"] = "none"; os.environ["RA"] = "1"; os.environ["ASSIST"] = "descend"; os.environ["PLANCHECK"] = "0"
os.environ["COMPOSITE"] = os.environ.get("CF", "swap2_L11v_closedform_v2"); os.environ["CF_GATE"] = "1"; os.environ["PHASE_GATE"] = "0"; os.environ["LEVER"] = "1"
exec(compile((Path(__file__).parent / "cf_pg.py").read_text(), str(Path(__file__).parent / "cf_pg.py"), "exec"))
