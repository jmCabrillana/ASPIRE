"""Library star map by PLACE in SmolVLA (data path left->right). Above the spine: recipe cards (shape = kind of edit, colour = how
general). Below each place: atlas measurements, facts, dead ends and untried leads at that place. Bottom: LoRA adapters (span places)."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, textwrap
from matplotlib.colors import LinearSegmentedColormap
X0, X1, Y0, Y1 = -30, 30, -27.2, 25.5; W = 40; fig = plt.figure(figsize=(W, W * (Y1 - Y0) / (X1 - X0))); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.axis("off")
g = np.linspace(0, 1, 800); R = np.hypot(*np.meshgrid(g - .5, (g - .5) * .77)); ax.imshow(R, extent=(X0, X1, Y0, Y1), cmap=LinearSegmentedColormap.from_list("b", ["#123a7a", "#081a3f", "#030a1c"]), zorder=0)
rng = np.random.default_rng(3); n = 4200; ax.scatter(rng.uniform(X0, X1, n), rng.uniform(Y0, Y1, n), s=rng.exponential(.6, n), c="white", alpha=rng.uniform(.15, .7, n), lw=0, zorder=1)
def glow(p, q, w=1.6, a=1., curve=.12, dash=False, col="#dfe9ff"):
    t = np.linspace(0, 1, 80); d = np.array(q, float) - p; nrm = np.array([-d[1], d[0]]) * curve; P = np.array(p, float) + np.outer(t, d) + np.outer(np.sin(np.pi * t), nrm)
    for lw, al in (((w * 9, .03), (w * 5, .06), (w * 2.5, .14)) if not dash else ()) + ((w, .9),):
        ax.plot(P[:, 0], P[:, 1], color=col, lw=lw, alpha=al * a, solid_capstyle="round", ls=(0, (3, 3)) if dash else "-", zorder=2)
def star(x, y, s, col="#ffffff", m="o", z=4, hollow=False, halo=True):
    if halo:
        for k, al in ((14, .04), (8, .08), (4, .18), (1.6, .5)): ax.scatter(x, y, s=s * k, c=col, alpha=al, lw=0, zorder=z, marker="o")
    sz = s * (2.2 if m == "*" else 1.1 if m == "D" else 1)
    if hollow: ax.scatter(x, y, s=sz, facecolors="none", edgecolors=col, lw=1.6, marker=m, zorder=z + 1, linestyle="--")
    else: ax.scatter(x, y, s=sz, c=col, marker=m, lw=.8 if m != "x" else 2.4, edgecolors="white" if m != "x" else None, zorder=z + 1)
BB = dict(bbox=dict(boxstyle="round,pad=0.25", fc="#06122c", ec="none", alpha=.82))
def T(x, y, s, size, col="white", box=False, **k): ax.text(x, y, s, fontsize=size, color=col, family="DejaVu Sans", zorder=6, **(BB if box else {}), **k)
COL = {"G": "#7ee8a8", "T": "#ffd479", "1": "#ff8a8a"}; SH = {"w": "D", "a": "o", "m": "*"}
sx, sy = 1.22, 1.12
PL = [("INPUTS", "image patch grid, state token", -20, 0), ("SmolVLM", "vision encoder + 16 language layers;\nbuilds the keys/values the expert reads", -11, .6),
      ("EXPERT CROSS-ATTENTION", "odd expert layers read\nthe SmolVLM keys/values", -2.5, .9), ("EXPERT MLP / RESIDUAL", "2048 neurons per layer;\nwhere the action takes shape", 7, .6),
      ("FLOW OUTPUT", "velocity at each of 10 steps\n-> 50-action chunk", 18, 0)]
P = {i: np.array((x * sx, y)) for i, (_, _, x, y) in enumerate(PL)}
C = [("R16", "scene shift + look-ahead", "patch grid shifted ~10 ways; the best plan is kept at the output", "30/30 vs 1", "1", "a", (-22.5, 6), 0),
     ("R07", "rank-one word edit", "VLM layer 1 MLP: unknown word mapped to a known one, ~1 s", "29/30 vs 1", "T", "w", (-15, 5.5), 1),
     ("R08", "routed adapters", "VLM layer 2 key switches an adapter on", "33/60 vs 1, old tasks kept", "T", "w", (-11.5, 10), 1),
     ("R14", "slot bridge + servo", "destination word given a trained partner's keys/values, odd layers", "26/30; 17 released", "1", "a", (-6.5, 5.5), 2),
     ("R19", "spectral vote mixer", "picture x0, sentence x2 on cross-attn outputs, DCT modes 0-2", "27/30; no transfer", "1", "a", (-3.5, 10.5), 2),
     ("R03", "eight action knobs", "vectors at expert layer 0: x y z, rotations, gripper, speed", "gain 0.86-1.10, unseen tasks", "G", "a", (3.5, 5), 3),
     ("R04", "gated feedback controller", "knobs + camera error + integral", "18/30 vs 0; 28/30 after R05", "1", "a", (.5, 10), "R03"),
     ("R12", "reach retarget", "knobs toward the object seen", "29/30 vs 0", "1", "a", (5.5, 10.5), "R03"),
     ("R13", "re-aim by view setpoint", "knobs until the wrist cam sees the trained view", "25/30 vs 0", "1", "a", (10.5, 10), "R03"),
     ("R17", "general reach", "find object -> position, height, gripper by knobs", "200/200, preregistered", "G", "a", (3, 14), "R03"),
     ("R09", "weight circuits", "appended MLP neurons: WHEN gate x WHAT write", "15/60 in sim, old tasks kept", "T", "w", (10.5, 4.2), 3),
     ("R10", "steering -> weights compiler", "R04 compiled into 6 appended neurons, expert layer 4", "18/30 (program 16)", "1", "w", (14, 7.3), "R09"),
     ("R15", "guidance + mirror", "classifier-free guidance on the instruction", "strict undo 27/30 vs 0", "1", "m", (17.5, 4.6), 4),
     ("R18", "self-contrast", "v(A) + w (v(A) - v(B)), parts of the input hidden", "24/30, all released", "1", "m", (18.6, 9.6), 4),
     ("R20", "sentence compass", "velocities of 8 trained sentences mixed, flow steps 5-9", "29/30, 22 stay", "1", "m", (16.5, 13.6), 4),
     ("W1", "rotary-phase key fix (weights only)", "rewording shifts token positions; closed-form phase rotation in k_proj, expert L3/7/11/15, 0.09% of weights", "10/30 vs 0, verified; below its teacher (X1)", "1", "w", (-8, 14.3), 2),
     ("W2", "visual transport + name alias", "connector + 2 name-token rows, closed form, 0.66% of weights", "30/30 vs 0; original layout 22 -> 0/30 (X1)", "1", "w", (-20, 11), 1),
     ("A1", "in-range neuron actuator", "R17 logic + 48 named atlas neurons at <= 6x RMS (strict: 96 at <= 4x)", "29/30 vs 0 (strict 24/30)", "1", "a", (10, 14.5), 3)]
# below each place: (kind, title, text).  kinds: atlas (measured here), fact, tool, dead, lead, run
XK = {"atlas": ("#7fe7ff", "h"), "fact": ("#cfe0ff", "o"), "tool": ("#9ff0c4", "o"), "dead": ("#9aa3b8", "x"), "lead": ("#c9a6ff", "o"), "run": ("#ffb36b", "o"), "next": ("#ffb36b", "o")}
EX = {0: (-29.3, [("fact", "the image sets the reach", "Every libero_object target sits in one of two trained spots; even an exact word swap moves the grasp only 40-50%."),
                  ("dead", "camera repairs without paired views", "Synthetic-only view distillation, self-distilled camera successes, attention damping: no lift."),
                  ("lead", "register patches (RegiSteer)", "OpenVLA 0 -> 65% on LIBERO-PRO swap. Test: does masking a few register patches move the plan more than content patches?")]),
      1: (-18.6, [("tool", "extra key/value memory (wordmix)", "A sentence added as extra keys/values beside the instruction induces 63% of its own plan (cross-attention layers only, offline)."),
                  ("fact", "words are read, not thought in", "Vocabulary intact; image-patch states decode to noise; image tokens never see the instruction (their keys/values are replaceable in closed form)."),
                  ("dead", "position-shift census (pre-registered)", "Rotary position fix recovers a median 9% over 24 rewordings (>= 50% on 5): a case study, not a general cause."),
                  ("lead", "directions found without labels (CDS)", "pi0.5 dictionary. Test: how many of 64 directions move the plan > 3 cm, vs random?"),
                  ("atlas", "keystone = attention sink on 'the'", "VLM L3 unit 962 fires ~300 on every 'the' (2 weights carry it); deleting it: goal 1 10/10 -> 1/10. Rewordings drop 'the': ~1/3 of their gap.")]),
      2: (-7.6, [("fact", "destination is read, not stored", "Re-read from the instruction's keys/values by cross-attention (expert L11 among the largest). Patching expert MLP L0/L4/L8: 0%."),
                 ("fact", "3 proprio key/value heads anchor the descent", "Expert L1 g3, L3 g1, L3 g3. An anchor: removing them is worse."),
                 ("dead", "re-anchoring the proprio heads", "Bends the carry 6-10 cm, then saturates (0/10)."),
                 ("dead", "plate POSITION through heads", "Programming the plate position through attention heads: ~11 cm error at best."),
                 ("fact", "state token = instruction register", "The 8 cross-attention layers carry 85-100% of the instruction effect, the state token alone 72-78%; image tokens 0%.")]),
      3: (3.4, [("atlas", "72 knobs, layers 0, 4, 8 (measured 22 Dec)", "Every hand feature writable in reach, transport, prerelease: gain 0.5-1.2, random <= 0.09. Dense: ~900 of 2048 neurons carry 90%."),
                ("atlas", "in-range writers (atlas run, 22 Dec)", "4-8 neurons at <= 4x RMS: y .92, z .91, rz .91, x .83, ry .74 (expert L12-15); gripper/speed in L0-1; random sets beaten 19-52x."),
                ("fact", "linearly readable at the MLP input", "Yes: holding, hand x/y (~1 cm at L4), 'over the plate'. No: plate position, hand-to-plate vector."),
                ("dead", "dials as success knobs", "Lesion sweeps: success is a soft cliff, pace is graded; hand-only slowing breaks grasps (gripper keeps the plan's schedule)."),
                ("fact", "what survives the closed loop", "Arm commands are rates: writes persist. Gripper reads only the sign. An edit can bring an event forward (early release), not postpone it."),
                ("atlas", "all 73,728 neurons + 480 heads (phase 1)", "240 episodes; expert L0 587/1034 lead x and y in every phase; 'holding' readers L3-8 (AUROC .82-.86).")]),
      4: (15.2, [("fact", "destination decided late", "In the LAST 3-5 of 10 flow steps: instruction key/value swap 94%, knob 83-96%, adapter 81%."),
                 ("fact", "place memory is language-free", "Once holding, the empty instruction keeps 11.2 of 10-12 cm of the place."),
                 ("fact", "the flow erases early writes", "A push at flow step k survives .06 (k=0) ... .48 (k=8), .99 (k=9): write at the last step only."),
                 ("lead", "overwrite the 50 action tokens", "Not All Features (SmolVLA 52% override). Test: which token range carries grasp vs place?")])}
AD = (-11, -19.2)
A = [("R01", "paired-view distillation", "LoRA on vision + VLM, gated on the image", "30/40 vs 18", "T", (-28.5, -19.6), [1]),
     ("R11", "homing adapter", "LoRA on VLM + expert, then off", "36/40 vs 23", "T", (-25, -24.2), [1, 2, 3]),
     ("R02", "language distillation", "LoRA on VLM + expert, gated on unseen wording", "29/40 vs 6", "T", (-15.5, -24.8), [1, 2, 3]),
     ("R05", "self-distillation", "a program's successes -> LoRA; minimal: expert L11 q/v", "16-19/30 from 1 success", "G", (-6, -24.4), [2]),
     ("R06", "place-memory bank", "keys from SigLIP features -> layout adapter or knob lever", "129/240 vs ~1", "T", (-2.2, -20.2), [1, 3])]
ADX = [("dead", "summing two adapters", "Two adapters encoding the same correction, merged: overshoot, 1/10. Rule: never sum them."),
       ("dead", "start pose by imitation", "Own successes 20/40 vs 24/40; 157 demos + LoRA 33 vs 26/60, n.s. (R11 works: it teaches only the way back).")]
# ---- spine
for i in range(4): glow(P[i] + (1.1, 0), P[i + 1] - (1.1, 0), 3.0, curve=-.04); ax.annotate("", xy=P[i + 1] - (1.0, 0), xytext=P[i + 1] - (1.6, 0), arrowprops=dict(arrowstyle="-|>", color="#dfe9ff", lw=2, mutation_scale=28), zorder=3)
for i, (nm, sub, x, y) in enumerate(PL):
    x *= sx; star(x, y, 560, "#bcd4ff"); T(x, y - 1.1, nm, 19, "#cfe0ff", ha="center", va="top", weight="bold", box=True); T(x, y - 2.0, sub, 10.5, "#a9bde6", ha="center", va="top", style="italic", box=True)
pos = {}
def card(cid, nm, how, ev, tg, kind, xy):
    x, y = xy; star(x, y, 130 if tg != "G" else 280, COL[tg], SH[kind]); pos[cid] = np.array(xy)
    T(x + .45, y + .12, cid, 16, COL[tg], ha="left", va="bottom", weight="bold", box=True); T(x + .45, y - .02, nm, 10.5, "white", ha="left", va="top", box=True)
    w = textwrap.wrap(how, 36); T(x + .45, y - .5, "\n".join(w) + "\n" + ev, 7.3, "#b8c8ea", ha="left", va="top", linespacing=1.5, box=True)
for cid, nm, how, ev, tg, kind, xy, par in C:
    xy = (xy[0] * sx, xy[1] * sy); card(cid, nm, how, ev, tg, kind, xy); q = P[par] if isinstance(par, int) else pos[par]; glow(q, xy, 1.0, curve=.1)
glow(pos["R16"], P[4] + (0, .6), .7, a=.5, curve=-.12, dash=True); glow(pos["R20"], P[1] + (0, .6), .7, a=.5, curve=.18, dash=True)
T(14.0, 17.2, "R20: sentences built in SmolVLM, mixed at the output", 8, "#9fb3dd", ha="center", style="italic")
T(-8, 1.5, "R16 also keeps the best plan at the output", 8, "#9fb3dd", ha="center", style="italic")
# ---- extras below each place
def extra(x, y, kind, title, text, wrap=50):
    c, m = XK[kind]; star(x, y, 60 if kind != "atlas" else 110, c, m, hollow=kind in ("lead", "next"), halo=kind not in ("dead",))
    tag = {"lead": "untried lead · ", "dead": "dead end · ", "atlas": "atlas · ", "tool": "tool · ", "fact": "", "run": "running · ", "next": "next · "}[kind]
    T(x + .4, y + .05, tag + title, 9.6, c, va="bottom", weight="bold", box=True)
    T(x + .4, y - .12, "\n".join(textwrap.wrap(text, wrap)), 7.4, "#c4cfe8" if kind != "dead" else "#a7adbd", va="top", box=True, linespacing=1.35)
for i, (x, items) in EX.items():
    prev = P[i] - (0, 3.3); gp = 2.15 if len(items) > 5 else 2.55
    for j, (k, ti, tx) in enumerate(items):
        y = -4.9 - j * gp; glow(prev, (x, y), .55, a=.45 if k != "dead" else .25, curve=.04, dash=k in ("dead", "lead"), col="#dfe9ff" if k != "dead" else "#9aa3b8"); extra(x, y, k, ti, tx); prev = (x, y)
# ---- adapters
star(*AD, 400, "#c8b6ff", "D"); T(AD[0], AD[1] + .7, "LoRA ADAPTERS", 18, "#d9ccff", ha="center", weight="bold", box=True)
T(AD[0], AD[1] - .9, "trained low-rank weights; span several places", 10, "#bfb2e6", ha="center", style="italic", va="top", box=True)
glow(pos["R08"], AD, .7, a=.35, curve=.1, dash=True)
for cid, nm, how, ev, tg, xy, touch in A:
    card(cid, nm, how, ev, tg, "w", xy); glow(AD, xy, 1.0, curve=.08)
    for t in touch: glow(xy, P[t] - (0, .5), .5, a=.18, curve=.06, dash=True)
for j, (k, ti, tx) in enumerate(ADX):
    q = (3.4, -19.8 - j * 2.6); glow(AD if j == 0 else (3.4, -19.8), q, .5, a=.25, curve=.05, dash=True, col="#9aa3b8"); extra(*q, k, ti, tx, wrap=44)
# ---- primitives band (dissection rounds 1-2)
PC = "#7fe7ff"
T(-29.4, 23.55, "Weight-edit primitives from dissection (22-23 Dec): reusable, built in closed form from the frozen weights", 13.5, PC, weight="bold")
T(-29.4, 22.85, "filled = holds in the simulator · hollow = offline only, or one case · all in weightlib/primitives (16 tests pass)", 10, "#a9bde6")
PR = [("axis_write / when / plan_affine", "EXPERT MLP · 2 appended units per axis at the last flow step", "gain .93-1.03, unseen tasks .94-.97; gated off .003", True),
      ("speed dial", "EXPERT L0 · gain on the planned rate, last flow step", "pace x.75-1.25 as predicted (+-.05) on short tasks; long task needs a gate", True),
      ("eager release", "EXPERT L1 head 12 x3", "early openings 5/10 vs 0-2 frozen, at every replan cadence", True),
      ("retarget = redirect + state register", "CROSS-ATTENTION k/v, 2-4x dose", "picks the newly named object 4/10, 5/10; random 0; 1 draw/pair", True),
      ("query_clock(delta)", "CROSS-ATTENTION q_proj, odd layers, data-free", "shifts the plan in time (84-98% pure shift); +3 keeps success, ~10% faster", True),
      ("redirect(A -> B)", "CROSS-ATTENTION k/v, one frame", "word read as another: .60-.83 offline; reach follows the image", False),
      ("shift_write(L, gate)", "FLOW OUTPUT · plan advanced only in free space", "faster on 3 tasks, success not improved", False)]
for j, (nm, how, ev, ok) in enumerate(PR):
    x, y = -28.6 + j * 8.35, 21.4
    star(x, y, 150, PC, "s", hollow=not ok)
    T(x + .45, y + .05, nm, 11.5, "white", va="bottom", weight="bold", box=True)
    T(x + .45, y - .15, "\n".join(textwrap.wrap(how, 36)) + "\n" + "\n".join(textwrap.wrap(ev, 36)), 8.4, "#b8c8ea", va="top", linespacing=1.4, box=True)
ax.plot([-29.4, 29.4], [19.75, 19.75], color="#2a4a80", lw=1.2, zorder=2)
# ---- title, running work, legend
T(-29.4, 24.75, "SmolVLA weight-edit library · by place in the network", 30, weight="bold")
T(-29.4, 19.15, "Below the line: left to right = the data path. Cards = recipes (R), weight files (W), atlas actuator (A), hung from the place they edit. Under each place: measured, known, ruled out, or to try.", 11.5, "#a9bde6")
rx, ry = 14.6, -17.4; T(rx, ry + 1.1, "Status (24 Dec)", 14, "#ffb36b", weight="bold")
for j, (k, ti, tx) in enumerate((("fact", "moved object: edits vs training (held-out /30: swap / original / neighbour task)", "frozen 0/22/26; edit 30/0/not run; LoRA on 16+16 demos 17/23/not run; LoRA distilled from edit + frozen, no demos 28/22/1; the same + protection from six neighbour tasks 23/24/18"),
                                 ("fact", "programming by weights: concepts, compiler, circuits", "three word swaps A -> B: 0 -> 28, 21, 27/30, held-out, dose set by rule. Compiled rule 'plate -> stove': 29/30 vs 0, held-out; untrained task 26 -> 20. Hand-built visual gate: reach 10/10, success 1/10 (dev)"))):
    extra(rx + .2, ry - j * 2.0, k, ti, tx, wrap=62)
lx, ly = 14.6, -22.4; T(lx, ly + .9, "Legend", 14, "#dbe5fb", weight="bold")
L1 = [("D", "#dfe9ff", "card: weight change"), ("o", "#dfe9ff", "card: activation write"), ("*", "#dfe9ff", "card: mix of several runs")]
L2 = [("o", COL["G"], "general / many tasks"), ("o", COL["T"], "a few tasks or one family"), ("o", COL["1"], "one task so far")]
L3 = [("s", "#7fe7ff", "primitive (reusable weight edit)"), ("h", XK["atlas"][0], "atlas measurement"), ("o", XK["fact"][0], "fact about the network"), ("x", XK["dead"][0], "dead end"), ("o", XK["lead"][0], "untried lead (paper)")]
for col_i, Ls in enumerate((L1, L2, L3)):
    for j, (m, c, s) in enumerate(Ls):
        x, y = lx + .3 + col_i * 5.2, ly - j * .8; star(x, y, 70, c, m, hollow=s.startswith("untried"), halo=m != "x"); T(x + .5, y, s, 10, "#dbe5fb", va="center")
T(29.6, -26.85, "Evidence = held-out success vs frozen VLA", 10, "#a9bde6", ha="right")
fig.savefig("library_starmap.png", dpi=120, facecolor="#030a1c"); fig.savefig("library_starmap.svg", facecolor="#030a1c"); print("ok")
