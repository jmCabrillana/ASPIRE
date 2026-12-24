"""compiler lens · driver of the sequential passes (GPU, run through ./gpu).

  python -m weightlib.compiler_run lens_compiler/specs/m4.spec [--only STUDENT[,STUDENT]] [--measure-max 40]

pass 0  frozen                     (reference row)
pass 1  closed-form                (compiler_closed; saved lens_compiler/ckpt/<program>_closed.pt)   -> MEASURE
pass 2  distil, one per student    (teachers: pass-1 model on target banks, frozen on protect banks; no demonstrations)
                                   (saved lens_compiler/ckpt/<program>_<student>.pt, weights-only, apply.py format) -> MEASURE
Every pass appends one JSON line to lens_compiler/out/<program>.passes.jsonl and prints a table row; the spec's checks decide
'pass' per row. The exported checkpoint is re-applied through apply.py and compared with the live student (export check)."""
import sys, os, json, time, argparse, random
from pathlib import Path
sys.path[:0] = [str(Path('.').resolve()), str(Path('library/weights').resolve())]
import numpy as np, torch
from weightlib import compiler_core as C, compiler_closed as CC
import apply as AP

OUT = Path("lens_compiler/out"); CK = Path("lens_compiler/ckpt")


def plans(lab, fr, seeds=(0,), instr=None):
    """(len(seeds), N, 50, 7) plans under the CURRENT weights."""
    return np.stack([np.stack([lab.chunk(o, instr or ins, seed=s * 1000 + j) for j, (o, ins, _) in enumerate(fr)]) for s in seeds])


def teacher_instr(bank):
    return bank.teacher.split(":", 1)[1].strip('"') if bank.teacher.startswith("instr:") else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("spec"); ap.add_argument("--only", default="")
    ap.add_argument("--measure-max", type=int, default=40); ap.add_argument("--skip-train", action="store_true")
    a = ap.parse_args()
    P = C.parse(open(a.spec).read()); OUT.mkdir(parents=True, exist_ok=True); CK.mkdir(parents=True, exist_ok=True)
    log = OUT / f"{P.name}.passes.jsonl"
    from steer.rollout import Policy
    from steer.lab import Lab
    pol = Policy(); lab = Lab(pol); vla = pol.policy
    t0 = time.time()
    data = {n: C.frames(b, Lab.load) for n, b in P.banks.items()}
    meas = {}
    for n, fr in data.items():
        step = max(1, len(fr) // a.measure_max)
        meas[n] = fr[::step][:a.measure_max]
    print({n: (len(d), len(meas[n])) for n, d in data.items()}, flush=True)

    # ---- pass 0: frozen reference (4 noise seeds -> sampling variance), teacher plans that need only the frozen model
    ref = {}
    for n, fr in meas.items():
        fz = plans(lab, fr, seeds=(0, 1, 2, 3))
        ref[n] = {"frozen": fz[0], "var": C.sampling_var(fz)}
        ti = teacher_instr(P.banks[n])
        if ti:
            ref[n]["instr_teacher"] = plans(lab, fr, instr=ti)[0]

    # ---- pass 1: closed form
    closed_path = CK / f"{P.name}_closed.pt"
    if P.closed:
        patch = CC.compile_closed(P.closed, model=vla); torch.save(patch, closed_path)
        undo = AP.apply_module(vla, str(closed_path))
        try:
            for n, fr in meas.items():
                ref[n]["closed"] = plans(lab, fr)[0]
        finally:
            undo()
        cnt = CC.count(patch)
    else:
        for n in meas:
            ref[n]["closed"] = ref[n]["frozen"]
        cnt = {"changed": 0, "added": 0, "total": 0}

    def teacher_of(n):
        b = P.banks[n]
        if b.teacher == "edit":
            return ref[n]["closed"], ref[n]["frozen"]
        if b.teacher.startswith("instr:"):
            return ref[n]["instr_teacher"], ref[n]["frozen"]
        return ref[n]["frozen"], ref[n]["closed"]

    def rows_for(get_plan):
        rows = []
        for n in meas:
            t, alt = teacher_of(n)
            rows.append(C.bank_row(n, P.banks[n].role, get_plan(n), ref[n]["frozen"], t, alt, ref[n]["var"]))
        return rows

    def emit(name, label, count, dof, rows, extra=None):
        byb = {r["bank"]: r for r in rows}
        checks = []
        for kind, bank, op, thr in P.checks:
            ok, v = C.check_ok(kind, op, thr, byb[bank])
            checks.append({"check": f"{kind}({bank}) {op} {thr}", "value": round(v, 4), "ok": ok})
        rec = {"time": time.strftime("%T"), "program": P.name, "pass": name, "label": label, "weights": count, "dof": dof,
               "banks": rows, "checks": checks, "all_ok": all(c["ok"] for c in checks), **(extra or {})}
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"PASS {name:18s} {label:12s} changed+added={count['total']:>9d} dof={dof:>9d} all_ok={rec['all_ok']}", flush=True)
        for r in rows:
            print(f"   {r['bank']:6s} {r['role']:8s} n={r['n']:3d} nats_frozen={r['nats_frozen']:9.2f} "
                  f"nats_teacher={r['nats_teacher']:9.2f} agree={r['agree']:.2f}", flush=True)
        for c in checks:
            print("   check", c, flush=True)
        return rec

    emit("0_frozen", "frozen", {"changed": 0, "added": 0, "total": 0}, 0, rows_for(lambda n: ref[n]["frozen"]))
    if P.closed:
        r1 = emit("1_closed", "closed-form", cnt, cnt["total"], rows_for(lambda n: ref[n]["closed"]), {"ckpt": str(closed_path)})
        if r1["all_ok"]:
            print("closed-form pass satisfies every check: no distillation needed", flush=True)

    # ---- pass 2: distillation, one row per student
    if a.skip_train:
        arts = {}
        np.savez_compressed(OUT / f"{P.name}_plans.npz", **{f"{n}__{k}": v for n in ref for k, v in ref[n].items()})
        return
    only = set(filter(None, a.only.split(",")))
    tgt = [n for n, b in P.banks.items() if b.role == "target"]
    pro = [n for n, b in P.banks.items() if b.role == "protect"]
    mode = P.distil.get("targets", "rollout")
    train = {}
    for n in tgt + pro:
        fr = data[n]
        b = P.banks[n]
        if (b.label or mode) == "relabel":   # DAgger-style: the teacher's own plan on the (student-visited) frame, no executed actions
            use_closed = b.teacher == "edit" and P.closed
            undo = AP.apply_module(vla, str(closed_path)) if use_closed else None
            try:
                ti = teacher_instr(b)
                train[n] = [(o, ins, lab.chunk(o, ti or ins, seed=7000 + j)) for j, (o, ins, _) in enumerate(fr)]
            finally:
                if undo:
                    undo()
            print(f"relabelled {n}: {len(fr)} frames with the {'closed-form' if use_closed else 'frozen'} teacher", flush=True)
        else:
            train[n] = [(o, ins, ch) for o, ins, ch in fr]
    groups = [train[n] for n in tgt] , [train[n] for n in pro]
    arts = {}
    for sname, call in P.students.items():
        if only and sname not in only:
            continue
        name, args, kw = call; kw = dict(kw)
        lr = kw.pop("lr", P.distil.get("lr", 1e-4)); steps = kw.pop("steps", P.distil.get("steps", 2000))
        torch.manual_seed(0); random.seed(0)
        st = C.make_student(vla, (name, args, kw))
        dof = st.dof(); ts = time.time()
        losses = train_student(pol, st, groups, steps, lr, balance=P.distil.get("balance", 1))
        try:
            cand = {n: plans(lab, fr)[0] for n, fr in meas.items()}
            patch = st.patch(); patch["notes"] = f"{P.name}/{sname}: {name}{args}{kw} distilled {steps} steps lr {lr}; " + patch["notes"]
        finally:
            st.detach()
        path = CK / f"{P.name}_{sname}.pt"; torch.save(patch, path)
        undo = AP.apply_module(vla, str(path))          # the ARTIFACT (apply.py, model dtype) is what gets measured and run
        try:
            art = {n: plans(lab, fr)[0] for n, fr in meas.items()}
        finally:
            undo()
        exp_err = float(max(np.abs(art[n] - cand[n]).max() for n in meas)); arts[sname] = art
        live = rows_for(lambda n: cand[n])
        emit(f"2_distil_{sname}", "distilled", CC.count(patch), dof, rows_for(lambda n: art[n]),
             {"ckpt": str(path), "student": f"{name}{args}{kw}", "steps": steps, "lr": lr, "final_loss": float(np.mean(losses[-100:])),
              "train_min": round((time.time() - ts) / 60, 1), "export_max_abs_err": exp_err,
              "live_student_agree": {r["bank"]: r["agree"] for r in live}})
    np.savez_compressed(OUT / f"{P.name}_plans.npz", **{f"{n}__{k}": v for n in ref for k, v in ref[n].items()},
                        **{f"{n}__art_{s}": v for s, d in arts.items() for n, v in d.items()})
    print("done", round((time.time() - t0) / 60, 1), "min", flush=True)


def train_student(pol, st, groups, steps, lr, balance=1, log_every=250):
    vla = pol.policy
    for q in vla.parameters():
        q.requires_grad_(False)
    params = list(st.parameters())
    for q in params:
        q.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = random.Random(0)
    flat = [[x for g in grp for x in g] for grp in groups]
    allx = flat[0] + flat[1]
    losses = []
    vla.train()
    try:
        for step in range(steps):
            if balance and flat[0] and flat[1]:
                o, ins, ch = rng.choice(flat[step % 2])
            else:
                o, ins, ch = rng.choice(allx)
            acts = torch.from_numpy(ch).float(); pad = 50 - len(acts)
            batch = pol.batch(o, ins)
            batch["action"] = torch.cat([acts, acts[-1:].repeat(pad, 1)]).unsqueeze(0)
            batch["action_is_pad"] = torch.tensor([[False] * len(acts) + [True] * pad])
            loss, _ = vla.forward(pol.pre(batch))
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss))
            if (step + 1) % log_every == 0:
                print(f"   step {step + 1}: loss {np.mean(losses[-log_every:]):.4f}", flush=True)
    finally:
        vla.eval()
        for q in params:
            q.requires_grad_(False)
    return losses


if __name__ == "__main__":
    main()
