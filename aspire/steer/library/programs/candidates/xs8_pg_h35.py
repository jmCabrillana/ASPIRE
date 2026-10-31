"""(HOLD_ON=35 variant) TRANSFER OF A LAYOUT ADAPTER TO A LAYOUT IT NEVER SAW, with phase gating (session 4, E72).
The swap-2 self-distilled adapter (kbdistil_swap2_expert: re-memorised the plate position of spatial_swap 2) attached only AFTER the
frozen VLA has grasped and lifted (held for HOLD_ON=20 steps), + descend assist (z knob when the hand stalls after the transport).
In spatial_swap 8 the plate stands where it stands in spatial_swap 2 (different instruction, different pick bowl). Attached from the
start, the foreign adapter makes the bowl slip during the lift (7-9/10 lost vs 0/10 frozen); switched on after the lift it is a
pure 'place memory'. Dev spatial_swap 8: eps 0-9 6/10, 10-19 7/10 (frozen 0/10; ungated 1-2/10). Wrapper around adapter_pg.py."""
import os
from pathlib import Path
os.environ["RA_ADAPTER"] = "kbdistil_swap2_expert"; os.environ["RA"] = "1"; os.environ["ASSIST"] = "descend"; os.environ["PLANCHECK"] = "0"; os.environ["HOLD_ON"] = "35"
exec(compile((Path(__file__).parent / "adapter_pg.py").read_text(), str(Path(__file__).parent / "adapter_pg.py"), "exec"))
