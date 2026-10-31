"""cf_reach.py with K=3. Wrapper."""
import os
from pathlib import Path
os.environ["CF_K"] = "3"; os.environ.setdefault("BY_INSTR", "1")
exec(compile((Path(__file__).parent / "cf_reach.py").read_text(), str(Path(__file__).parent / "cf_reach.py"), "exec"))
