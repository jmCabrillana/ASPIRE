# R02 · Language distillation adapter gated on unseen wording (reworded instructions)

**Symptom.** Same scene and task, instruction reworded or padded. The frozen VLA fails (spatial language 6/40).

**Discovery.** Paraphrase failures are LEXICAL: the verb lives in its own token's KV, with no summary token (E01, E02, E15).
The internal teacher is the same frozen VLA given the closest TRAINED wording, retrieved by a base LM (`tools/retrieve_trained.py`,
dev only). Distilling teacher chunks into the VLA under the real paraphrase (DAgger states) moves the fix inside the network, so
the instruction reaches the VLA unchanged. Earlier sessions solved paraphrases by rewriting text, which is now forbidden.
Turning that into an in-network fix was the costly step.

**How to apply.** `tools/kd_train.py --teacher lang --where vlm,expert` on frozen episodes under the paraphrases, with `--pool`
of dev paraphrases. Gate: `steerlib.canon.Dialect.unseen(words)` (bigrams never seen in trained instructions).

**Reference code.** `programs/candidates/plus_lang_kd3.py`, adapter `kd_lang_s3`.
In-network alternative for a single word: R07.

**Evidence.** Held-out 29/40 vs 6/40. Second start state 15 vs 8 (weaker: repeat before relying on it).
