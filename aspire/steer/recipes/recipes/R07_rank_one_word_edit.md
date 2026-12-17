# R07 · Rank-one word edit "unknown word = known word" (in-network, one sentence pair)

**Symptom.** A single unknown or rare word breaks the instruction.

**Discovery.** The verb lives in its own token's KV (E15). A closed-form rank-k MLP edit at VLM layer 1 maps the new word's key to the
known word's value. It is fitted from ONE sentence pair and 2 observations in ~1 s; the layer was found by a sweep against the
patching bound (E16). Exact word deletion: pad-masking (R 0.995), not attention masking (0.61).

**How to apply.** `steerlib/lexedit.py`; program `programs/candidates/lexedit_live.py`; stored edits `edits/*.pt`.

**Evidence.** goal_lan 7 29/30 vs 1/30, 9 26/30, 8 25/30 (with deletion).

**Limits.** Lexical substitutions only; long rephrasings need R02.
