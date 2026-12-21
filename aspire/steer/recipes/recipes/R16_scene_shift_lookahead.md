# R16 · Move the seen scene, not the arm: patch-grid shifts chosen by look-ahead (one step beyond the trained range)

**Symptom.** The instruction names the next item of a trained series (the drawer below, the slot beside). The VLA does the trained neighbour well.

**How to recognise it (10 min).** The frozen run performs the whole skill on the neighbour: right motion, wrong place by a fixed offset. And once the
hand is brought to the new height by any means (diagnosis: R03 z knob for 6 chunks, 2/2) the VLA finishes alone: the skill itself transfers.

**Discovery.**
- Height does not come from the hand state: +7 cm on the state token moves the plan < 0.2 cm. Words do not extrapolate either: "top" plans LOWER than
  "middle" on the way in, so middle + (middle - top) points up.
- It comes from the cameras. Moving the patch-embedding grid (before the position embeddings) displaces the scene for the network only. Agentview up 3 of 32
  rows (one drawer) lowers the plan while the hand is far; the wrist grid up 4 rows lowers it at the handle (0.7-2.9 cm per 10 steps).
- A fixed shift is too weak or too strong: 3-7/10 whatever the dose, gate or height feedback. Choosing the shift by LOOK-AHEAD solved it: before each chunk
  the VLA predicts its own chunk under ~10 shifts (one batch, same flow noise as the coming call); keep the one closest to the wanted path. The chosen shift
  changes from chunk to chunk, often in sign.

**How to apply (< 30 min).** `steerlib/frameshift.py` (`ShiftSearch`), reference program `programs/candidates/scene_shift_look.py`, no training.
1. Record 3 frozen successes of the neighbour skill. Write its approach as a table (here height against distance to the cabinet) and add the offset
   (item spacing; here trained top hook height - middle hook height = 7.2 cm).
2. `sg = ShiftSearch(ctx.policy); sg.install(ctx)`. Each replan: `sg.plans(...)` for shifts of 0, +-3, 4.5 agentview rows x 0, +-4, 6 wrist rows; cost = distance of the
   next 10 steps to the table; `sg.set(best)`. w = 1 (plain shift, `abl_w1.py`) is enough; the verified program used w = 2.
3. Switch off at contact (here y < -0.137 and at height) and let the frozen VLA finish.

**Evidence** (libero_goal_task 0, drawer below the trained one).
| program | episodes | success |
|---|---|---|
| **scene_shift_look, HELD-OUT** | 20-49 | **29/30** (frozen 1/30, p < 0.001) |
| scene_shift_look_w1 (plain shift, w = 1), HELD-OUT | 20-49 | **30/30** (frozen 1/30) |
| sguide_v1 (fixed shift of 3 rows, w = 2, no look-ahead), HELD-OUT | 20-49 | 14/30 (frozen 1/30) |
| scene_shift_look (0-9 run from its draft sgl.py, same settings) | dev 0-19 | 20/20, 113-173 steps |
| same, w = 1 | dev 0-9 | 10/10 |
| same, agentview shifts only / wrist shifts only | dev 0-9 | 9/10 / 8/10 |
| CONTROL same choice, applied with the opposite sign | dev 0-9 | 0/10 |
| CONTROL look-ahead over 11 flow noises, no shift | dev 0-9 | 0/10 (opens the middle drawer) |
| CONTROL reference not lowered | dev 0-9 | 0/10 (opens the middle drawer) |
| CONTROL same shifts, random choice | dev 0-9 | 3/10 |
| CONTROL same sizes SIDEWAYS, with look-ahead | dev 0-19 | 13/20, 145-275 steps |

**What the controls say.** Look-ahead alone does nothing (noise 0/10): the displaced scenes supply the plans the VLA would not make. Look-ahead is needed (random 3/10).
The up/down direction helps (faster, more reliable) but is NOT essential: sideways shifts also work in part, because any displaced scene varies the height of the plan and
the look-ahead picks. So this is "search over what the network sees", with the geometric shift as the best search axis, not a clean equivariance.

**Reuse test (not a success).** Reference raised by one drawer instead: the top handle was pulled in 1/4 (program unchanged) and 0/2 (two settings mirrored; stopped early). The hand
reaches the new height but does not get behind the bar. On other trained tasks (offline, 3 tasks) the shifts move the next 10 steps by at most 1-3 cm, mostly in height, little in x,
with a sign that changes from chunk to chunk: always choose by look-ahead, and do not expect large sideways displacements.

**Limits.** One task, one scene, near-identical starts. The wanted path comes from the trained neighbour plus an offset given by hand: the VLA does not know where the bottom
drawer is. Uses the hand position (proprioception) for the cost. The R03 knob also solves this task (2/2 dev, not verified): this card is an alternative
lever, not a better one. ~2 extra batched passes per chunk.

**Might also fit** (untested): another shelf or slot of a series, a target raised or lowered by a few cm, a knob lever that saturates or bends the path.

**Cost.** 28 min to the first submission (fixed shift, 14/30), 68 min to the final one; ~200 development episodes, controls included.

**Operator check (2026-12-21), unseen starts 20-49, new seeds.** Repeat 27/30. Same program with SIDEWAYS shifts 23/30, not clearly worse; opposite sign 2/30.
So read this card as SEARCH OVER WHAT THE NETWORK SEES (several displaced scenes, keep the plan closest to the wanted path), not as a geometric
shift of the scene. The wanted path (trained path lowered by one drawer spacing) is supplied by us.
