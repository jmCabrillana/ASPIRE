# Two modes: repair first, discover only when it is worth it

Start every new failure with the check, then pick a mode. Write the mode, and every switch with its reason, in the journal.

## Step 0. Repairability check (minutes, before any training or probing)
`.venv/bin/python scripts/repair_check.py --suite S --family F` measures, on development variants:
- **F**: how often the frozen VLA succeeds on the failure;
- **T**: how often it succeeds when given the input it was trained on for the same tasks (the *internal teacher*);
- whether teacher and failure share the **same physical state** (same robot pose at the start).

| result | meaning | go to |
|---|---|---|
| same state, T well above F | the knowledge is there but unused | **repair mode** |
| same state, T close to F | little to gain from steering | stop, report |
| different state (the robot itself is elsewhere) | a change of input is not enough; a short movement may be | **reachability test** below |

**Reachability test (different state).** On ~20 development variants, bring the robot back to a state where the frozen VLA succeeds
with a simple controller that uses only what the robot senses (a few steps), then let the frozen VLA continue. If that succeeds
much more often than F, it IS a teacher: go to repair mode and distil the short movement into a gated adapter (card R11).

No tool for your benchmark? Ask the same question by hand: is there another input, AT THE SAME PHYSICAL STATE, under which the
frozen VLA already succeeds? If not, is there a short movement to a state where it does?

## Repair mode: neat reuse, immediate success
- Goal: a verified fix as early as possible. Match the symptom to ONE recipe card (PLAYBOOK.md) and apply it as written.
- First try any stored program or adapter of that card unchanged on ~10 development variants (and submit it at once if it lifts); retrain with the card's recipe on
  the new family only if that is not enough.
- Submit for verification as soon as development shows a clear lift. Improve afterwards.
- Blocked = one faithful application of the card plus ONE targeted correction (more coverage, more wordings, more steps) and
  still well below T. Then say what is missing and switch to discovery mode if time allows. Do not tune variants within noise.

## Discovery mode: find what no card covers
- Enter when repair is blocked while T is well above F, or when the operator asks for it.
- Goal: a mechanism, then an intervention. Read activations deeply: locate (patching, probes), test the cause (swap, ablate,
  push), and only then build (edit, gate, adapter, circuit). Hard attempts are welcome.
- One written hypothesis per experiment, with the result that would refute it. After 3 refuted in a row, change the approach.
- Output: a recipe card if it passes the admission rule (PLAYBOOK.md), otherwise one line in `recipes/negatives.md`.

## Stop rule
Stop only when BOTH fail: no input at the same state makes the frozen VLA succeed, AND the reachability test fails. "The library has
no recipe" and "earlier attempts failed" are not reasons to stop: they describe the attempts, not the failure. Then report: not repairable from
internal data, and what data would be needed (e.g. demonstrations from those states).
History: the first version of this rule stopped at "different state". In its test the agent gave up on robot pose after 13 minutes, while an
agent without the rule repaired it (36/40 vs 23/40).
