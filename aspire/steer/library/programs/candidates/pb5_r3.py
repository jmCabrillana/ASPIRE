"""place_bank5 with round-3 place memories learned from the bank's own use: spot A = pmA1 (18 successes of v5 on swaps 0 and 8,
the two layouts no adapter was trained on), spot B = pmB3 (39 successes on swaps 7 and 9). Known layouts unchanged. Wrapper."""
import os
from pathlib import Path
os.environ.setdefault("PLACE_A", "pmA1"); os.environ.setdefault("PLACE_B", "pmB3")
exec(compile((Path(__file__).parent / "place_bank5.py").read_text(), str(Path(__file__).parent / "place_bank5.py"), "exec"))
