"""Transfer test (session 4): adapter kbdistil_swap2_expert on a layout it never saw (RA=1, ASSIST=descend). Wrapper around adapter_ra.py."""
import os
from pathlib import Path
os.environ["RA_ADAPTER"] = "kbdistil_swap2_expert"; os.environ["RA"] = "1"; os.environ["ASSIST"] = "descend"; os.environ["PLANCHECK"] = "0"
exec(compile((Path(__file__).parent / "adapter_ra.py").read_text(), str(Path(__file__).parent / "adapter_ra.py"), "exec"))
