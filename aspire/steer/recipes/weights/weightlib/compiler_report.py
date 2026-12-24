"""compiler lens · the compiler's DECISION from a pass log (lens_compiler/out/<program>.passes.jsonl), CPU only.

Rules (stated before use, 23 Dec 15:20):
  1. pass 1 (closed form) passes every check                    -> DONE closed-form, no data needed.
  2. pass 1 fails a TARGET/target-check bank                      -> NEEDS EXTERNAL DATA (no internal teacher shows the behaviour).
  3. pass 1 passes target checks but fails a protect/check bank  -> NEEDS INTERNAL-TEACHER DATA (rollouts of the pass-1 model on
     target scenes + frozen on protected scenes, no demonstrations) and a distillation pass.
  4. among distilled students that pass every check, choose the one with the fewest trainable DOF; if none passes, report the
     best by (number of checks passed, then min agreement) and flag 'no student passes'.
Rules added during block 1 (evidence: lens_compiler/JOURNAL.md):
  5. offline agreement on the 10-token prefix is NOT an acceptance test (M4: inverted in sim); the final gate is a dev simulator
     check of target, protected AND an untrained known task. Lead: 50-token endpoint agreement ordered m4c students correctly.
  6. the protect banks must include the target's nearest neighbours (same suite / layouts): other suites do not protect it.
  7. do not distil a pass-1 effect that is small relative to the policy's sampling spread from executed actions (P3 pace x.77).
usage: python -m weightlib.compiler_report lens_compiler/out/m4.passes.jsonl
"""
import sys, json


def decide(recs):
    by = {r["pass"]: r for r in recs}
    closed = by.get("1_closed")
    out = {}
    if closed is None:
        out["closed"] = "no closed-form pass"
    else:
        bad = [c for c in closed["checks"] if not c["ok"]]
        if not bad:
            out["closed"] = "DONE closed-form (rule 1)"
        else:
            out["closed"] = ("NEEDS INTERNAL-TEACHER DATA + distillation (rule 3): closed form fails " +
                             ", ".join(c["check"] for c in bad))
    studs = [r for r in recs if r["pass"].startswith("2_distil_")]
    ok = [r for r in studs if r["all_ok"]]
    if ok:
        best = min(ok, key=lambda r: r["dof"])
        out["choice"] = f"{best['pass']} (dof {best['dof']}, artifact {best.get('ckpt')})"
    elif studs:
        key = lambda r: (sum(c["ok"] for c in r["checks"]), min(c["value"] for c in r["checks"]))
        best = max(studs, key=key)
        out["choice"] = f"no student passes; best {best['pass']} ({key(best)[0]}/{len(best['checks'])} checks)"
    return out


def table(recs):
    lines = []
    for r in recs:
        cs = " ".join(f"{c['check'].split()[0]}={c['value']:.2f}{'' if c['ok'] else '*'}" for c in r["checks"])
        lines.append(f"{r['pass']:18s} {r['label']:12s} dof={r['dof']:>9d} changed+added={r['weights']['total']:>9d}  {cs}")
    return "\n".join(lines)


if __name__ == "__main__":
    recs = [json.loads(l) for l in open(sys.argv[1])]
    last = {}
    for r in recs:                     # keep the latest record per pass name
        last[r["pass"]] = r
    recs = list(last.values())
    print(table(recs)); print(json.dumps(decide(recs), indent=1))
