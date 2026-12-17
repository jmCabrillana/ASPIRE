# R08 · Routed adapters: switch an adapter on only when the VLA's own key matches (learn without forgetting)

**Symptom.** A new task from one demo, or many task-specific adapters, where an always-on adapter breaks known tasks.

**Discovery.** An always-on one-demo LoRA forgets (known tasks 19 -> ~5/20; another case 19 -> 0/20). Routing on the VLA's own
instruction x scene key (VLM layer 2 language + agentview tokens), with a threshold set against the most similar library
instructions, keeps known tasks at 19/20. The general rule, found three times: an entry's gate must match what it encodes
(retrieval gate needed for reuse: ungated swap adapter 0/10 on its source layout).

**How to apply.** `steerlib/router.py`, `tools/compile_route_key.py`; entry `adapt_routed.py`.

**Evidence.** 33/60 on 6 new LIBERO-90 tasks (1/60 frozen), known tasks 19/20.
