# Two modes: repair reuses the playbook, discovery extends it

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
**Purpose: enrich the playbook with new techniques that make later repairs fast.** The score on the task at hand is the evidence, not the goal.
- Enter when the operator asks for it (the usual way, with its own time budget), or when repair is blocked while T is well above F.
- **Read first, build second.** Start from the network's own activations, not from a controller. Hard and unusual analysis is welcome:
  - structure: Fourier / DCT over action tokens, flow steps or image patches; dynamic modes (Koopman); curved manifolds; Jacobian singular
    vectors; sparse or shared decompositions; attention graphs; switches among neurons and heads;
  - the VLA's own language space: decode hidden states into words; large sets of contexts (manner, state, relation, narration, other
    languages, odd tokens); context active only at some layers, tokens or phases, or added as memory beside the instruction.
- **Prove the structure before using it**: it beats a null of the same size, predicts recordings held back, and an edit changes the action chunk
  as predicted while its control fails. A quantity that can be read is not yet a lever: linear probes read the grasp point well and did not steer it.
- Text used internally is also run as a plain prompt; if that does as well, call it a prompt rewrite.
- One written hypothesis per experiment, with the result that would refute it. After 3 refuted in a row, change the approach.
- Untested leads from recent papers: `IDEAS_FROM_PAPERS.md`.
- Known levers (R03 knobs, servos, word swap, guidance, scene shift) are baselines here.
- Output: a recipe card if it passes the admission rule (PLAYBOOK.md), with symptom, how to recognise it, how to apply it in under 30 minutes,
  control and limits; otherwise one line in `recipes/negatives.md`. Its reuse by repair mode is the real test of a card.

**Discoveries made during repair.** They happen and are welcome (R11 came from one). Do not hunt for them there: finish the fix first, then write the surprise in the
journal in one line (what, evidence, cheapest test). If it needs no more than ~15 minutes to check with a control, do it and write a card; if more,
leave it as a lead for a discovery run.

## Stop rule
Stop only when BOTH fail: no input at the same state makes the frozen VLA succeed, AND the reachability test fails. "The library has
no recipe" and "earlier attempts failed" are not reasons to stop: they describe the attempts, not the failure. Then report: not repairable from
internal data, and what data would be needed (e.g. demonstrations from those states).
History: the first version of this rule stopped at "different state". In its test the agent gave up on robot pose after 13 minutes, while an
agent without the rule repaired it (36/40 vs 23/40).
