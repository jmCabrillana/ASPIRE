"""write_entries.py: assemble library/atlas/new_entries.json from the measured JSONs of this run (and closed-loop results passed in closed_loop.json)."""
import json; from pathlib import Path
A = Path(__file__).resolve().parents[1]; M = A / "measured"
CL = json.load(open(M / "closed_loop.json")) if (M / "closed_loop.json").exists() else {}
def pick(src, feat, kind, k):
    return next(e for e in json.load(open(M / src)) if e["feature"] == feat and e["kind"] == kind and e["k"] == k)
def entry(id_, e, site, does, status, file, cmd, extra=None):
    ctl = dict(random_same_size_push_max=e["random_max"], ratio_vs_random=round(abs(e["gain"]) / max(e["random_max"], 1e-3), 1),
               flip_sign=e["flip_gain"], shuffled_units=e["shuffle_gain"], consistency_sign=e["consistency"])
    d = dict(id=id_, kind="write (sparse in-range neuron set)", site=site, does=does,
             gain=f"{e['gain']} command units ({e['feats']} feature {e['feature']}), cross-talk max {e['crosstalk_max']}",
             file=file, source="ATLAS run 2026-12-22", status=status, units=e["units"], coef=e["coef"],
             push_rms=max(e["push"]), natural_max_rms=e.get("natural_max_rms"), crosstalk=dict(zip(["x", "y", "z", "rx", "ry", "rz", "grip", "speed"], e["crosstalk"])),
             controls=ctl, n_obs=e["n_obs"], reproduce=cmd)
    if extra: d.update(extra)
    return d
for e in json.load(open(M / "inrange_B4_mlp-head.json")): e.setdefault("feats", "e42")
R = "cd atlas && source env.sh && .venv/bin/python library/atlas/tools/sig_all.py && .venv/bin/python library/atlas/tools/inrange_search.py 4 mlp,head 4,8"
F1 = "atlas/measured/inrange_B4_mlp-head.json"
def e42(feat, k):
    e = pick("inrange_B4_mlp-head.json", feat, "mlp", k); e["feats"] = "e42"; return e
N = json.load(open(M / "natural_n10.json")) if (M / "natural_n10.json").exists() else {}
out = []
for feat, k, does in [("x", 4, "moves the chunk endpoint in x (3 cm per gain 1) holding the other 7 features"),
                      ("y", 4, "moves the chunk endpoint in y, cleanest writer found (cross-talk 0.05)"),
                      ("z", 4, "moves the endpoint in z; side effect on speed (0.40)"),
                      ("rz", 8, "turns the wrist about z (0.3 rad per gain 1), all 8 neurons in expert L15"),
                      ("ry", 8, "turns the wrist about y"),
                      ("speed", 4, "changes the speed of the first 10 steps, 3 of 4 neurons in expert L0"),
                      ("rx", 8, "turns about x: clean but weak in range (0.46 at 8 neurons)")]:
    e = e42(feat, k); e["natural_max_rms"] = [N.get(u) for u in e["units"]] if N else None
    layers = sorted({int(u.split(".")[1][1:]) for u in e["units"]})
    out.append(entry(f"write.inrange.{feat}.k{k}", e, f"expert MLP neurons {', '.join(e['units'])} (layers {layers}); additive on down_proj input, all 50 action tokens, all 10 flow steps",
                     does, "measured", F1, R))
ev = json.load(open(M / "inrange_swap5early_B4_mlp_k4-8-16.json"))
for feat in ("x", "y", "z"):
    e = next(x for x in ev if x["feature"] == feat and x["k"] == 16)
    out.append(entry(f"write.inrange.{feat}10.swapfloor.k16", e, f"expert MLP neurons {', '.join(e['units'])}; additive, all tokens and flow steps",
                     f"moves the first-10-step displacement in {feat} on the object floor scene; one axis of the final-test actuator", CL.get("status", "measured"),
                     "atlas/measured/actuator.json", "cd atlas && source env.sh && SIG_REC=$PWD/outputs/programs/frozen/libero_object_swap__5 SIG_FEATS=early SIG_TAG=_swap5early SIG_ALLCHUNKS=1 ONLY=x,y,z,grip sh -c '.venv/bin/python library/atlas/tools/sig_all.py && .venv/bin/python library/atlas/tools/inrange_search.py 4 mlp 4,8,16'",
                     dict(closed_loop=CL.get("summary"))))
G = M / "grip_decision_B4.json"
if G.exists():
    for e in json.load(open(G)):
        if (e["kind"], e["k"]) not in (("mlp", 16), ("head", 4)): continue
        mlp = e["kind"] == "mlp"
        out.append(dict(id="write.inrange.grip.k16" if mlp else "write.grip.heads.decision.k4",
                        kind="write (sparse in-range neuron set)" if mlp else "write (head gains, phase-gated)", site=", ".join(e["units"]),
                        does=("gripper writer, 9 of 16 neurons in expert L0-L1 (rx writers are in L13-14: the two separate by depth); same gain on decision and saturated chunks"
                              if mlp else "gains in [0,3]x on 4 expert heads (x3 L10.5, L0.13, L11.6; L13.10 off) push the gripper toward closing ONLY on decision chunks"),
                        gain=f"decision chunks {e['gain_decision']} vs saturated chunks {e['gain_saturated']} command units (1 = 0.5 grip action); cross-talk {max(abs(x) for q, x in enumerate(e['crosstalk']) if q != 6):.2f}",
                        file="atlas/measured/grip_decision_B4.json", source="ATLAS run 2026-12-22", status="measured", units=e["units"], coef=e["coef"],
                        push_rms=4.0 if mlp else "head gain 0x..3x", controls=dict(random_same_size_max=e["random_max"], ratio_vs_random=round(e["gain_decision"] / e["random_max"], 1),
                        flip=e["flip"] if mlp else "not valid for heads (negates the head)", shuffled_units=e["shuffle"]), n_obs=e["n_eval"],
                        reproduce="cd atlas && source env.sh && cd library/atlas/tools && ../../../.venv/bin/python grip_decision.py 4"))
out.append(dict(id="map.writer_depth.expert", kind="map (first-order, per 1-RMS push)", site="all 16 x 2048 expert MLP neurons, 16 x 15 expert heads",
                does="largest in-range effect per neuron: translation x/y/z, ry, rz in expert L12-L15 (purity 0.9+); speed and gripper in L0-L1; rx weak everywhere (L13-14). Earlier sparse sets were searched at L0 only, hence 30-570x RMS",
                gain="sum |effect| per RMS on x by layer: L0 4.5, L1-L9 2.2-3.6, L12 6.1, L13 7.6, L14 8.1, L15 8.3", file="atlas/measured/sig_all.npz", source="ATLAS run 2026-12-22",
                status="measured", units="all", push_rms=1, controls="first-order map; individual sets verified above", n_obs=81,
                reproduce="cd atlas && source env.sh && .venv/bin/python library/atlas/tools/sig_all.py"))
Rd = M / "readers.json"
if Rd.exists():
    r = json.load(open(Rd))["holding"]; top = [t for t in r["top"] if abs(t["auroc_eval"] - .5) > .3][:4]
    out.append(dict(id="read.holding.expert_L3-L5", kind="read (single neurons)", site=", ".join(t["unit"] for t in top),
                    does="read 'holding an object' (finger gap 4-34 mm from proprioception); candidates for the WHEN of a gated grip/transport circuit",
                    gain="eval AUROC " + ", ".join(f"{t['unit']} {t['auroc_eval']}" for t in top), file="atlas/measured/readers.json", source="ATLAS run 2026-12-22",
                    status="measured", units=[t["unit"] for t in top], push_rms=0,
                    controls=dict(random_neuron_eval_auroc_absdev_p95=r["random_neuron_eval_absdev_p95"], shuffled_labels_within_file_top3=r["shuffled_label_auroc_top3"]),
                    n_obs=r["n_eval"], reproduce="cd atlas && source env.sh && .venv/bin/python library/atlas/tools/readers.py"))
XD = M / "crossdomain.json"
if XD.exists():
    xd = {r["id"]: r for r in json.load(open(XD))}
    for e in out:
        if e["id"] in xd: e["transfer_floor_scene"] = {k: v for k, v in xd[e["id"]].items() if k != "id"}
for e in out:
    if "swapfloor" in e["id"]:
        e["status"] = "held-out"; e["held_out"] = "atlas_reach (x10+y10+z10 sets, <= 6 RMS) libero_object_swap/5 eps 20-49: 29/30 vs frozen 0/30 (driver, PROMOTED)"
        e["transfer"] = "same program, no refit: libero_object_swap task 0 (alphabet soup) 5/5, task 3 (bbq sauce) 5/5, dev eps 0-4"
K32 = M / "inrange_swap5early_B4_mlp_k32.json"
if K32.exists():
    ks = json.load(open(K32)); act = json.load(open(M / "actuator32.json"))
    out.append(dict(id="write.inrange.xyz10.swapfloor.k32", kind="write (in-range neuron sets, 3 axes)", site="expert MLP, 32 neurons per axis (91 distinct), L0-L2 and L10-L15; list in measured/actuator32.json",
                    does="moves the first-10-step displacement x/y/z on the floor scene; strict in-range actuator of the final test",
                    gain="x10 %.2f, y10 %.2f, z10 %.2f command units at 4 RMS; cross-talk outside speed <= 0.21" % tuple(e["gain"] for e in ks),
                    file="atlas/measured/actuator32.json", source="ATLAS run 2026-12-22", status="held-out", units=act["sets"], push_rms=4.0,
                    natural_max_rms="see inrange_swap5early_B4_mlp_k32.json",
                    controls=dict(random_max=[e["random_max"] for e in ks], flip=[e["flip_gain"] for e in ks], shuffled=[e["shuffle_gain"] for e in ks]), n_obs=ks[0]["n_obs"],
                    held_out="atlas_reach_k32p4b (per-axis clipping, every set <= 4 RMS; 5 shared units can reach 8) libero_object_swap/5 eps 20-49: 24/30 vs frozen 0/30 (driver, PROMOTED); dev 9/10",
                    reproduce="SIG_REC=... SIG_FEATS=early SIG_TAG=_swap5early SIG_ALLCHUNKS=1 ONLY=x,y,z .venv/bin/python library/atlas/tools/inrange_search.py 4 mlp 32; build_actuator.py ... 32 x,y,z actuator32.json"))
out.append(dict(id="trade.units_vs_push.final_test", kind="map (closed-loop trade-off)", site="final-test actuator variants",
                does="how many named neurons, how far pushed, decides whether the repair works",
                gain="12 neurons (x.k4,y.k4,z.k4 from the spatial scene, unchanged) <= 6 RMS: 3/10 dev; 48 neurons <= 4 RMS: 6/10; 48 <= 6 RMS: 10/10 dev, 29/30 held-out; 96 <= 4 RMS: 9/10 dev, 24/30 held-out",
                file="library/programs/candidates/atlas_reach*.py", source="ATLAS run 2026-12-22", status="closed-loop", units="see actuator*.json", push_rms="4-6", controls="actuator off 0/10, wrong sign 0/5, shuffled 0/5", n_obs="dev eps 6-15",
                reproduce="scripts/run_program.py --program library/programs/candidates/atlas_reach_k4.py --suite libero_object_swap --task 5 --episodes 6-15"))
json.dump(out, open(A / "new_entries.json", "w"), indent=1); print(len(out), "entries")
