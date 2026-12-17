# Library (recipe edition)

Read `PLAYBOOK.md` first (symptom -> recipe card). Then:

| path | what |
|---|---|
| `recipes/R01..R09` | the reusable discoveries: symptom, why it works, cost to find, how to apply, reference code, evidence, limits |
| `recipes/facts.md`, `recipes/negatives.md` | how the network works; what not to retry |
| `steerlib/` | reusable Python (indexed in `steerlib/README.md`) |
| `tools/` | training and data tools (`kd_train.py`, `replay_prog.py`, `distil.py`, ...) |
| `programs/candidates/` | the recipe reference programs only |
| `adapters/`, `directions/`, `edits/`, `composites/` | stored weights the programs load |
| `INDEX.md` | held-out verification record |
| `archive/` | everything else (old programs, notebooks, earlier playbooks): history only |
