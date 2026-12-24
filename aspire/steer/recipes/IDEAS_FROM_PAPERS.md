# Leads from recent steering papers (read 2026-12-21, partly through summaries: check a paper before quoting it)
Not recipes: untested here. For discovery mode. Each needs a null, a failing control and a comparison with R03/R12-R18.

| lead | source | how it could look on SmolVLA | first cheap test |
|---|---|---|---|
| Learn from success versus failure: where in the network do they separate? Pick layer and action token by that score, push there | RoboIRS 2610.04681 (LIBERO-PRO, pi0.5 44->66%), COAST 2605.17144 | needs a task with 20-80% success: 10 good + 10 bad rollouts | is success readable from the first chunk, better than from the start state alone? |
| Optimal control through the layers: Jacobian per layer, small push at every layer instead of a big one at one | A-LQR 2604.19018 (LLMs) | expert L0-L15, target = wanted motion of the next 10 steps | same motion as R03 with less cross-talk or norm? |
| Steer along the curve on which places are stored, not along a straight line | Manifold steering 2605.05115, Curveball 2603.09313 (LLMs) | fit a surface to grasp-place activations from many scenes | does the straight line leave the data between two places? |
| Dictionary of directions found without labels, by how differently they change the flow | CDS 2611.39249 (pi0.5) | needs a small unsupervised fit: ask whether that counts as training | how many of 64 directions move the plan > 3 cm, against random ones? |
| Steer through a few "register" image patches that the action tokens attend to most | RegiSteer 2612.01958 (OpenVLA 0->65% on LIBERO-PRO swap) | find SmolVLA's most attended patches, solve one gradient step per call | does masking them move the plan more than masking content patches? |
| Overwrite the 50 action tokens with those of a successful run, then only parts of them | Not All Features 2603.19233 (SmolVLA 52% override) | patch by layer, time and token to find the skill's carrier | which token range carries "grasp" against "place"? |
| Write the wanted motion in the first part of the starting noise | Flow Control 2606.10180 | our runs found starting noise barely moves the plan (< 2 mm): LOW priority on SmolVLA | - |

**Prior art to cite, so we do not claim it.** Closed loop on activations in a VLA: CTRL-STEER 2606.00269 (PID on ~10 neurons). Mixing another instruction's velocity: a baseline in Instruction
Write-Back 2612.14234, which also reports that SmolVLA's image tokens do not carry the instruction (our "words" run found the same). Reward-guided sampling: VLS 2602.03973.
Activation steering for LIBERO-PRO: RoboIRS, CDS, RegiSteer.

**Tried.** Success versus failure (RoboIRS / COAST lead), 2026-12-21, SmolVLA on RoboCasa kettle and stand mixer, 60 tries each: success is not readable from the first call's expert
activations (AUC .37 and .53, shuffled 95% about .67). Only the first call was tested. Before retrying: check whether the outcome belongs to the scene or to chance, then read later calls.
