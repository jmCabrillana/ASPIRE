"""Transfer test (session 4): adapter kbdistil_multi4_expert, phase-gated (on after HOLD_ON=20 held steps), RA=1 ASSIST=descend. Wrapper around adapter_pg.py."""
import os
from pathlib import Path
os.environ["RA_ADAPTER"] = "kbdistil_multi4_expert"; os.environ["RA"] = "1"; os.environ["ASSIST"] = "descend"; os.environ["PLANCHECK"] = "0"; os.environ["HOLD_ON"] = "20"
exec(compile((Path(__file__).parent / "adapter_pg.py").read_text(), str(Path(__file__).parent / "adapter_pg.py"), "exec"))
