# The compiler (lens_compiler) — how to use it

Spec in, weights-only checkpoint out (`library/weights/apply.py` format: `deltas` + appended SwiGLU `grow`), every pass logged.

```
python -m weightlib.compiler_run lens_compiler/specs/<prog>.spec      # GPU, via ./gpu lens_compiler/jobs/c*.sh
python -m weightlib.compiler_report lens_compiler/out/<prog>.passes.jsonl   # CPU: table + decision
python lens_compiler/drv.py tag:cell:ck=<artifact>:0-9:33370 ...      # simulator check (GPU queue)
```

## Spec language (weightlib/compiler_core.py docstring is the reference)
| statement | meaning |
|---|---|
| `bank N files=GLOB role=target teacher=edit` | target situation: the behaviour is defined by the pass-1 edit's rollouts there |
| `bank N files=GLOB role=protect teacher=frozen` | protected situation: behaviour = frozen policy |
| `bank N ... role=check` (+`upto=6`, `success=0`) | measured only (held-out frames, off-target states) |
| `bank ... label=relabel` | DAgger targets: teacher's plan on the frame instead of the executed actions |
| `closed edit("ckpt")` / `closed alias("A","B")` | pass 1, closed-form / hand-designed (weightlib/compiler_closed.py) |
| `student n = lora(where=..., rank=..)` / `units(layers=(..), k=.., where=..)` | distillation sites (pass 2) |
| `distil steps= lr= targets=rollout|relabel balance=1` | flow-matching loss on teacher actions, target/protect alternated |
| `check agree(BANK) >= x` / `check nats(BANK) <= x` | offline acceptance |

## Passes
0 frozen reference (4 noise seeds -> per-frame sampling variance) · 1 closed form -> measure · 2 one distillation per student ->
export -> re-apply through apply.py -> measure the ARTIFACT. Rows: weights changed / added, trainable DOF, per bank
nats-vs-frozen, nats-vs-teacher, agreement, checks. Decision rules: `weightlib/compiler_report.py` docstring.

## Specs compiled
`specs/m4.spec`, `specs/m4b.spec` (program 1), `specs/p2.spec` (program 2), `specs/p3.spec` (program 3).
