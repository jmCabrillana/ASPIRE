"""B-spot place memory test (session 4): adapter rawhybrid_swap7_expert phase-gated (on after 20 held steps) + descend assist. Wrapper around adapter_pg.py."""
import os
from pathlib import Path
os.environ["RA_ADAPTER"] = "rawhybrid_swap7_expert"; os.environ["RA"] = "1"; os.environ["ASSIST"] = "descend"; os.environ["PLANCHECK"] = "0"; os.environ["HOLD_ON"] = "20"
exec(compile((Path(__file__).parent / "adapter_pg.py").read_text(), str(Path(__file__).parent / "adapter_pg.py"), "exec"))
