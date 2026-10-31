"""Transfer test (session 4): adapter kbdistil_multi4_expert on a layout it never saw (RA=0, ASSIST=release). Wrapper around adapter_ra.py."""
import os
from pathlib import Path
os.environ["RA_ADAPTER"] = "kbdistil_multi4_expert"; os.environ["RA"] = "0"; os.environ["ASSIST"] = "release"; os.environ["PLANCHECK"] = "0"
exec(compile((Path(__file__).parent / "adapter_ra.py").read_text(), str(Path(__file__).parent / "adapter_ra.py"), "exec"))
