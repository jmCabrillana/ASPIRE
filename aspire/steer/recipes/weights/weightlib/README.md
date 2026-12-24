# Weight programming tools

Run from the workspace root using `.venv/bin/python -m ...`. Source `jobs/common.sh` first. CUDA work in this workspace goes through `./gpu jobs/<job>.sh <seconds>`. The tools keep the vendored policy, runner, script and checkpoint loader unchanged.

## Apply an edit

```python
from weightlib import kernel as k
from weightlib.eval import Evaluator
from weightlib.attribute import site, attribute, rank_columns, ablate
from weightlib.dataset import rows, item

ev = Evaluator(seed=0, bs=8)
p = ev.core.pol
base = k.fingerprint(p)
mlp = site(ev.core, 16)  # expert layer 0
patch = k.scale_units(p, mlp, [1615], 0.0)
items = [item(r) for r in rows()[:2]]
effects = ev.paired(items, patch)
with k.applied(p, patch, base=base):
    changed = ev.run(items)
assert k.fingerprint(p) == base
z = attribute(ev, items, detail=True)
ids = rank_columns(z["contribution"], 6, k=4)
check = ablate(ev, items, ids)
print(ev.cost)
```

`inspect(model,prefix)` returns parameter names, shapes and dtypes. `slice(model,name,*indices)` returns a detached copy. `fingerprint` is a full SHA-256 over sorted state names, shapes, dtypes and bytes. It covers persistent buffers, excludes tokenizer and configuration. `diff(base,changed)` supports parameter changes and MLP growth. Floating subtraction and addition can round, so compare the resulting checkpoint after importing a diff. `apply(policy,patch_or_path,base=...)` returns the callable consumed by `undo`. Prefer the `applied` context to guarantee restoration on evaluation errors. Keep nested undos in reverse order.

## Typed patches

Builders take an unmodified policy and full parameter or module paths. They return a `Patch` compatible with `recipes/weights/apply.py`. The typed fields are `deltas: dict[str, Tensor]`, `grow: list[Growth]`, and `notes: str`. Each growth holds a module name and gate, up, down tensors. `export(patch,path)` creates a new torch weights-only file. Keep evidence in a separate JSON file. Use the supplied weights program for deployment, without any of the analysis hooks.

| Primitive | Arguments | Semantics |
|---|---|---|
| subtract_direction | model, parameter, ids, d, alpha | Normalize output vector d, subtract alpha times the projection of each selected column onto d. |
| redirect_key | model, parameter, K, V, C=None, ridge=0 | Closed-form covariance-protected write through steer.edit. K and V are vectors or column matrices. C must be invertible. Use ridge for dependent keys. |
| scale_units | model, mlp, ids, gains | Multiply selected down columns by scalar or per-unit gains. Zero ablates. |
| append_swiglu | mlp, G, U, D | Append k units, matrices (k,width), (k,width), (width,k). |
| rewire_head | model, attn, head, Q, K, V, O | Replace specified Q/K/V row blocks or O column block. K and V affect all three query siblings. Omit blocks to leave them alone. |
| merge_delta | *patches, allow_overlap=False | Compose base-relative deltas and concatenate growth. Also accepts raw parameter-to-delta maps. Reject overlapping nonzero coordinates by default, including shared KV writes. |

Overlap checks detect coordinate conflicts only. Correlated effects still need joint measurement. Use `apply(...,base=entry.base)` when consuming stored entries. Do not edit the base between construction and application.

## Evidence schema

`schema.Entry` serializes with `.save(path)` and `Entry.load(path)`. The required fields are string id, 64-character lowercase base hash, full site, primitive and payload path. Optional fields are layer-local integer units, reads (list), effect (mapping with units and statistic), validity (tasks, phases, flow steps and splits), evidence (offline, controls, simulator and retention paths), cost (passes, episodes, minutes), conflicts (list of ids) and status. Status is hypothesis, offline, negative or verified. Offline requires offline evidence. Verified additionally requires controls, simulator evidence and retention. The schema checks that evidence fields exist. Inspect the actual manifests before claiming a result. See `data/m2/*.json` for measured entries.

## Analysis conventions

`eval.features` follows the eight E42 features in `library/steerlib/knobs.py`. The order is x, y, z, rx, ry, rz, grip, speed. Translations sum 50 clipped commands with a 0.0095 m scale. Rotation sums the first 10 raw commands. Grip is their mean gripper command. Speed is the norm of the mean early translation command. `extras` gives clipped first-ten displacement and first positive/negative command indices (50 if absent). Neither is a physical contact measurement. `Evaluator.run` reuses Core's CPU-seeded noise broadcast to every observation. Paired comparisons preserve batch order and size. Each item is one chunk and ten flow steps. Reverse counts distinguish scalar batch VJPs from item-equivalent passes. Long gradient work should call `attribute` on separate small batches to release graphs.

`attribute` captures all down-projection inputs, all pre-O head outputs, and optionally attention by source. The returned contribution tensor has shape (batch,73728,8). Its negative predicts a column deletion. The summed derivative alone is the sensitivity to a constant activation offset. Rank on fit data, measure ablations on disjoint items. The last VLM layer's post-attention computation cannot reach later cached keys and yields structural zeros. Layer and unit ids are zero-based. Flat indices 0–40959 are VLM, then expert. `locate` converts them.

Run CPU tests with `.venv/bin/python -m unittest discover -t . -s weightlib`. Run the full model integration checks with `./gpu jobs/tests.sh 1200`. They check non-null changes, exact restoration and a maximum null action error below 0.01 for each primitive.

## Query the atlas

```python
from weightlib import atlas
atlas.inspect("expert", 0, 1615)
atlas.writers("grip", phase="transport", max_xtalk=.15)
atlas.readers("holding", min_auc=.90)
atlas.readers("hand_x")
```

The queries use the frozen tables only. Reader ranking uses discovery cross-validation. Missing test classes produce NaN. Writer cross-talk is the maximum mean absolute effect on another feature in command units. See `data/ATLAS_DATA.md` for file offsets, phase definitions and validation results.
