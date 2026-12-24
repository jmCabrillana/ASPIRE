# lens_concepts: DONE

Full tables are in `lens_concepts/RESULTS.md`, the predictions and the run-by-run record in `lens_concepts/JOURNAL.md`, and the findings in `shared/REGISTER.md` (lines tagged "concepts").

Every edit is **closed-form**: frozen weights plus offline activations of development frames, no optimiser. Simulator runs used development episodes 0-9 only, with seeds 13370+e. No held-out episodes were used, and nothing was written to shared/HELDOUT.md.

## Results

**Concept atlas.** 14 families, 62 concepts (58 distinct strings), 54 write pairs.
- Classes: objects in two scene sets, destinations in two scene sets, colours ×2, relations (left/right, drawer level, next to/on/...), landmarks, verbs ×3, quantifiers.
- Contrasts are generated automatically: 5 carrier templates per family, with instruction variants on the same saved frame and scene variants from other tasks. Fit and held-out sets are separated by template and by episode.

**READ** (held-out nearest centroid; `out/read_*.json`, `read_table.py`):
- A value is 100% decodable at its own tokens at every site.
- At the state token, from VLM L2: destinations 97-100%, goal objects 75-100%, libero_object nouns 67-90%, colour, relations, left/right and on/off 17-62%.
- READ does not predict WRITE.

**WRITE** (rec = held-out projection onto the frozen B-text plan gap; `table.py`, `sweep_table.py`):
- `emb` (row copy): exact (1.00) iff token counts match. It is a global alias: other sentences with the word move 2.7-4.7 × seed noise.
- `vlm{l}` (MEMIT-style least squares on VLM MLP-down at A's tokens): strength falls with depth, L0 .99 to L12 .10, and specificity rises.
- **`vlm2s`** (VLM L2 plus the state-token row) is the selective default: median .80 over 38 high-leverage pairs, known drift .19 × noise, B-text drift .05 of the gap, random .08.
- `xkv8s` (expert cross-attn k/v at all odd layers plus the state token) is the strongest (median .82) but unselective: known drift .45-6.4 × noise, B drift .05-1.24 of the gap (per-family medians).
- In the expert, only E7 carries the concept (.38).
- A token-count mismatch halves span writes (vlm2s .90 → .52). xkv8s keeps .77.

**Not writable by text, because the image or scene carries them** (text leverage, B-minus-A plan gap / seed noise, below 3):
- colour of the spatial bowls (0.3);
- absent containers (1.6);
- both/only (1.4);
- left/right and open/close are borderline (3.1-3.3).

**Pilot** (env = task with word A; instruction with word B, substituted by the driver; edit B → A):

| task | frozen, wrong word | edit | random | teacher |
|---|---|---|---|---|
| goal 'stove' → plate | 0/10 | xkv8s 8/10; vlm2 3/10, vlm2s 2/10; **vlm2s at alpha 1.5 9/10** (libero_object 0 9/10) | 0/10 (all arms) | 9/10 |
| goal 'bowl' → wine bottle | 0/10 | xkv8s 10/10, vlm2s 8/10; vlm2 1/10 | 0/10 | 9/10 |
| goal 'cabinet' → stove | 0/10 | vlm2 10/10, xkv8s 10/10 | 0/10 | 10/10 |
| spatial 'cookie box' → ramekin | 0/10 | xkv8s 0/10 at alpha 1, **7/10 at alpha 1.5**, 1/10 at alpha 2; vlm2 0/10; vlm2s 0/10 at alpha 1 and 1.5 (rec saturates at .69) | 0/10 at alpha 1, 1.5 and 2 | 9/10 |
| drawer top → middle | 8/10 (no window) | — | — | — |
| image-carried noun milk → ketchup | 9/10 | 5/10, 6/10 (hurts) | 10/10 | — |

Known tasks (same seeds; libero_10 4 frozen 3/10 from the compiler lens):
- At alpha 1: libero_object 0 10/10 (frozen 10/10) after goal-dest xkv8s, 9/10 after goal-obj vlm2s; libero_10 4 4/10 and 4/10.
- vlm2s at alpha 1.5 (goal-dest): libero_object 0 9/10.
- xkv8s at alpha 1.5 (spatial): libero_object 0 6/10 and libero_10 4 0/10. This is a real cost.

**Offline → closed loop:**
- Within a task, the site order is preserved.
- Across tasks it is a weak predictor: Spearman .13, Pearson .26 over 14 edit conditions, the dose arms included. rec .50 gives 8/10 on the object task, rec .60 gives 2/10 on the destination task, rec .76 gives 0/10 on the spatial task.
- Task tolerance decides. The spatial task needs rec of about .9, with a ceiling set by disruption. At the dose that repairs spatial 1, libero_object 0 already drops to 6/10, so that concept belongs to the distillation pass.

## Primitive for the compiler

`weightlib/concepts_atlas.write(core, A, B, templates, site='vlm2s', fr=None, prot=0.1, alpha=1.0)` returns `(patch, C0)`; save it with `concepts_core.save_ckpt`. The spec is in `lens_concepts/primitives/concept_write.md`, and the CPU tests are `python weightlib/test_concepts.py` (7 pass).

Recommended compile pass:
1. Check text leverage. Below 3, refuse: the concept is image-carried and needs a visual or distillation pass.
2. Compile `vlm2s`.
3. Measure rec_task on the target task frames.
4. Set the acceptance threshold for rec_task by tolerance:
   - coarse targets (plate, stove, cabinet, a distinct object): about .6-.8; these passed in sim at .59-.91;
   - fine choices (two identical bowls): about .9.

   Below threshold, raise alpha at **vlm2s** (1.25, then 1.5) while offline known drift stays under about .02 E42. vlm2s at alpha 1.5 on goal stove → plate gave 9/10, known drift .013, libero_object 0 9/10.

   Escalate to `xkv8s` only if that fails, and do not dose it up. xkv8s at alpha 1.5 repaired spatial 1 (7/10) but had known drift .099 and cost libero_object 0 (10 → 6/10) and libero_10 4 (3 → 0/10). Beyond that point, use the distillation pass.
5. Then run the distillation pass (edited teacher on the target scenes, frozen model on protected scenes) if retention matters.

## Refuted or negative
- Expert k/v is not a selective site, despite redirect's small drift at one frame.
- If the protection statistics exclude image tokens, the least squares rewrites image keys: drift 0.3-10, a bug I found and fixed.
- A text-swap leverage of 15 offline does not imply a closed-loop window (drawer level).
- Writing an image-carried word only hurts.
- Prediction P6 (success ≈ T × rec) is refuted, and dose is non-monotone.
- Embedding-row random controls move a third of the way to B (destroying A's reading), so rec must always be read against its random.

## Open questions
- Why does rec .60 on the destination task fail while .50 on the object task succeeds? The E42 features probably miss the release location; a per-phase or endpoint rec might work.
- Can a single dose-selection rule be found offline? For example, alpha at which rec_task reaches .9, capped by known drift.
- vlm2s at alpha 1.5 reached the teacher on goal stove → plate (9/10). On the spatial landmark it saturates: rec .67 → .69, 0/10, libero_object 0 10/10. What makes a concept vlm2s-saturating, and can that be predicted from the READ or sweep data?

## Next experiment
Run the compiler's distillation pass, using the xkv8s alpha-1.5 spatial write as the teacher (7/10), with protection on libero_object 0 and libero_10 4 to recover the known tasks. In parallel, run an endpoint-based rec as a better offline predictor.
