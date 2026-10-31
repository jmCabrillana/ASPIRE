"""place_bank4 with the self-learned layouts (swap 8, swap 0) on the gated + lever path (SELF_GATED). Wrapper."""
import os
from pathlib import Path
os.environ["SELF_GATED"] = "swap8,swap0"
exec(compile((Path(__file__).parent / "place_bank4.py").read_text(), str(Path(__file__).parent / "place_bank4.py"), "exec"))
