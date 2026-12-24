# Swarm playbook: what the public record supports (and what it doesn't)

Written 2026-12-23. Evidence-graded: **[V]** verified in a primary artifact I read, **[C]** claimed by a secondary page, **[?]** not found.

## 0. Bottom line

**There is no primary source on an agent *swarm* that built a ~100M LM from scratch.** The nearest thing, "nanowhale", is real, but the public record describes **one agent (Hugging Face's `ml-intern`) in a short session history, not a coordinated swarm**. Nothing I found has roles, a shared register, conflict handling or a budget ledger. Any "swarm built nanowhale" framing (e.g. agentwiki.org) is unsupported: that site did not resolve (DNS failure) and I could not read it, and I found no Latent Space article.

## 1. Nanowhale: what was actually done

Primary artifacts read (via `gh`, saved in `/home/jm/.claude/jobs/5ae278e5/tmp/swarm_traces/`):
- Code repo: https://github.com/huggingface/nanowhale (README, SUMMARY.md, commit log)
- Models: https://huggingface.co/cmpatino/nanowhale-100m-base and https://huggingface.co/cmpatino/nanowhale-100m (mirrors under HuggingFaceTB appeared in search)
- Agent: https://github.com/huggingface/ml-intern (archived; moved to HuggingChat, https://hf.co/chat/?mode=ml-intern)

**[V] Facts**
- ~110M params (41M embedding + 69M non-embedding), 8 layers, hidden 320, a miniature DeepSeek-V4 (MLA with 1 KV head, 4 routed + 1 shared expert with top-2 routing, hyper-connections, 1 MTP layer). It reuses DeepSeek's 129k tokenizer, so the embedding table is 37% of the parameters.
- Pretraining: 5,000 steps, ~2.6B tokens of FineWeb-Edu, 1×H100, 72 ms/step after `torch.compile` (from 122 ms), final loss ~5.3. SFT: 3,000 steps on smol-smoltalk. Held-out perplexity 13.62 (base) → 12.90 (SFT), a very small gain. Generations from the base are incoherent. SFT gives chat structure but hallucinated facts.
- SUMMARY.md reads as an agent's own session log: "Session 1 (previous)" wrote the model code, configs and scripts and ran the debug and main pretraining. "Session 2 (this session)" fixed the checkpoint, evaluated, ran SFT and uploaded. That is **two sequential sessions of one agent handing off through a summary file**, not parallel roles.
- The repo has 3 commits, all on 2026-05-04 (one code dump, two link migrations). **No run logs, traces or experiment register are public.** The Hub has `ml-intern-sessions` trace datasets (e.g. https://huggingface.co/datasets/clem/ml-intern-sessions), but a search found nothing nanowhale-specific, and I did not download or open any of them.
- Failures the agent hit and fixed (documented in README "Known Issues"): bf16 overflows to NaN (hyper-connections), so everything ran in fp32; `from_pretrained` re-initialises custom weights, so it switched to manual `load_state_dict`; the `_orig_mod.` prefix from `torch.compile` corrupted checkpoint keys (stripped from 270 keys).

**[C] Claims.** The announcement (relayed at https://www.threads.com/@sung.kim.mw/post/DX87cxbFa0M/ and a daily news log) says "ml-intern was given the task of training a tiny MoE with all DeepSeek-V4 advances; it trained a 100M MoE through pretraining and post-training". The same news log's extra detail (OpenScience / Nemotron-CrossThink data, seven difficulty-filtered ARC/SciQ/MMLU variants, 12 SFT rounds) does **not** match the repo's SFT (smol-smoltalk, 3k steps), so it probably describes a *different* ml-intern run. Treat it as unverified.

**Verified vs claimed on autonomy.** A human prompt plus agent-written everything is plausible, but the artifacts do not show how much human steering happened. The model is also tiny and undertrained (~26 tokens/param, perplexity barely beating a uniform guess on a 129k vocab). It is an **existence proof of an agent producing a working pipeline, not evidence of research quality**.

**What "transferred into the final model"?** Nothing is attributable per-agent. The only transferred artifacts are the code, configs and fixes above (compile speedup, fp32, state-dict loading).

## 2. Best related evidence on coordination (not 100M-LM-from-scratch)

**A. SkyPilot scaling Karpathy's autoresearch** (vendor blog, 2026-03-18; I read it): https://skypilot.ai/blog/scaling-autoresearch/
- Setup: **one** Claude Code agent driving 16 GPUs (13 H100, 3 H200) through a job queue. Each experiment was a fixed 5-minute `train.py` edit scored on val_bpb. `sky launch -d` once per cluster, then `sky exec` to queue jobs so no GPU idles.
- Speed: ~10 exp/h on 1 GPU vs ~90 exp/h on 16. ~910 experiments in 8 h (~700 valid, ~210 queued or crashed), val_bpb 1.003 → 0.974, ~9× faster to the same best than the simulated sequential baseline.
- State: no separate register. Coordination was per-cluster logs plus git commits of winners. Waves of 10–13 experiments in factorial grids exposed interactions that greedy search missed.
- Learned on its own: H200s give ~9% more steps in the same time budget, so it screened on H100 and confirmed top 2–3 on H200. Rankings did **not** always transfer across hardware (`FINAL_LR_FRAC` 0.03 beat 0.05 on H100, lost on H200).
- Gains came from *architecture* (width) more than tuning; returns fell below 1e-4 per experiment after ~700. Cost: ~$9 API + ~$260 GPU.
- Caveat: vendor post, single source, and its baseline is simulated.

**B. Shen et al., "An Empirical Study of Multi-Agent Collaboration for Automated Research"** (arXiv 2603.29632; I read the abstract only): https://arxiv.org/abs/2603.29632
- Compares one agent, "subagents" (parallel exploration then post-hoc merge) and an "agent team" (expert hand-offs before execution), under fixed time budgets, with git-worktree isolation and an explicit global memory.
- Subagents: resilient and high-throughput, good for broad shallow optimisation on tight budgets. Teams: more fragile (multi-author code), better for deep architectural refactors when compute is ample. No topology wins everywhere. Abstract gives no agent counts or budgets.

**C. Not relevant despite the name:** SmolSwarm-9B (https://huggingface.co/HuggingFaceSwarms/SmolSwarm-9B) fine-tunes a model *to be* a swarm member (secondary report: 84% of agents never posted to the shared board). It is not a from-scratch build, and I only saw search snippets.

## 3. Swarm organisation: what the evidence supports

| Question | Evidence |
|---|---|
| Roles | None documented for nanowhale. Paper B contrasts roleless parallel subagents with role-based teams. |
| Work split | SkyPilot: one planner, N workers, waves of ~10–13 jobs. Nanowhale: sequential sessions. |
| Shared state | Git commits + logs (SkyPilot); a prose SUMMARY.md handoff (nanowhale); "explicit global memory" (B). No schema or register format is public. |
| Verification | Only metric-based (val_bpb, perplexity, smoke eval). No cross-agent replication is documented. |
| Conflicts / failures | SkyPilot: ~23% of submissions lost to crashes and queueing. Nanowhale: bugs found by the agent itself. Paper B: multi-author code is the fragility. |
| Budget | SkyPilot: <$300 total. Nanowhale: 1 H100, cost not stated. |

## 4. Lessons for our setup (3 Claude agents, one GPU queue + findings register; atlas, weight compiler, circuits for a 450M robot policy)

These are *inferences* from the thin evidence above, not findings from a swarm study.

1. **Don't claim a swarm result.** Our own run would be among the better-documented public ones. Log everything (see 8), because nobody else's traces exist to compare against.
2. **Subagent-style, not team-style.** B and SkyPilot both favour parallel independent explorers with post-hoc consolidation for short, broad work. Give each agent its own worktree and output dir and a *disjoint question* (atlas / compiler / circuits). Reserve hand-off chains for the compiler's deep code changes, and give that one a single author.
3. **One queue, fixed-cost jobs.** SkyPilot's win was keeping the GPU never idle (queue the next job on submit) and fixing the experiment budget. With one GPU and tight RAM (our memory note: one sim job at a time), the gain is not 9×. It is removing idle gaps and crash-looping. Make every job a fixed-length, metric-printing script with a hard timeout, and have the queue reject a job whose predecessor is unread.
4. **Budget ~25% waste.** ~23% of SkyPilot submissions crashed or stalled. Pre-flight each job with a tiny smoke run (nanowhale's `debug.yaml`, 50 steps, is the right pattern) and check `free -g` first.
5. **Rankings may not transfer across conditions.** The LR result flipped across GPU types. In our case: a steering direction or compiled unit that wins on one task, seed or checkpoint may not on another. Require a **re-run on a second seed or condition before a register entry is marked "confirmed"**.
6. **Register entries need status and an owner.** Fields: claim, evidence path, seed/config hash, status (`proposed → replicated → contradicted`), author agent, and *which agent verified it* (never the author). Nothing public gives a better schema, and the "84% never posted" report suggests agents under-use shared boards unless writing is mandatory at the end of every job.
7. **Breadth first, then depth.** SkyPilot's gains came from a structural change (width), not the 700 later micro-tunings, and returns collapsed after ~700 runs. Cap tuning waves, and spend later budget on new mechanism ideas (atlas concepts, circuits) rather than on more sweeps of a compiler hyperparameter.
8. **Preserve traces.** Public nanowhale has code but no logs, so claims such as "agent-built" are unauditable. Keep the queue log, register history and per-agent transcripts in the repo or output dir.
9. **Pitfalls nanowhale hit that apply to us:** numerical overflow in non-standard architectures (bf16 → NaN), custom-weight loading that silently re-initialises (relevant to a *weight compiler*: always assert loaded tensors equal the written ones), and compile-wrapper key prefixes corrupting checkpoints. Add a round-trip check (write → reload → compare tensors and a golden output) to every compiled-weight job.
10. **Small, honest claims.** Nanowhale shows an agent can ship a working pipeline, not that it can do science. Judge our swarm on held-out, pre-registered checks, not on pipeline completion.

## 5. Gaps and caveats

- Not found: agentwiki.org content (DNS failure), the Latent Space coverage, nanowhale-specific ml-intern traces, any arXiv paper on a multi-agent from-scratch LM build. Search-engine summaries were used for the news-log and Threads items and for the SmolSwarm item; I did not open those pages myself.
- The ml-intern repo is archived, so its prompts and loop are only visible in the old tree (not read in detail).
- Local copies for audit: `/home/jm/.claude/jobs/5ae278e5/tmp/swarm_traces/` (`nanowhale_report.md` is a third-party analysis of the repo from croqaz/vintage-LLM, not a primary source; `mlintern_README.txt`). All treated as read-only data.
