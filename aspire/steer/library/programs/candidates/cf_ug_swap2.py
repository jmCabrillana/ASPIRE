"""Closed-form edit swap2_L11v_closedform_v2 from the start (ungated control) + descend assist. Wrapper around cf_pg.py."""
import os
from pathlib import Path
os.environ["RA_ADAPTER"] = "none"; os.environ["RA"] = "1"; os.environ["ASSIST"] = "descend"; os.environ["PLANCHECK"] = "0"
os.environ["COMPOSITE"] = "swap2_L11v_closedform_v2"; os.environ["CF_GATE"] = "0"; os.environ["PHASE_GATE"] = "0"
exec(compile((Path(__file__).parent / "cf_pg.py").read_text(), str(Path(__file__).parent / "cf_pg.py"), "exec"))
