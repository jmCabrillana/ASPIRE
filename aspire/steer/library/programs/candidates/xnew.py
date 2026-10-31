"""New plate spots (session 4): place_bank2 (nearest stored place memory phase-gated + feedback lever toward the searched plate)
with a wider lever clip (CLIP 0.3). Wrapper."""
import os
from pathlib import Path
os.environ["CLIP"] = "0.3"
exec(compile((Path(__file__).parent / "place_bank2.py").read_text(), str(Path(__file__).parent / "place_bank2.py"), "exec"))
