"""Produce reproducible human-readable tables from frozen discovery/test arrays."""

import json
import numpy as np
from .dataset import ROOT, rows, PHASES, split_mask
from .attribute import locate
from .eval import FEATURES, SCALE
from .atlas import readers


def neuron(i):
    stack, layer, u = locate(int(i))
    return f"{stack[0].upper()}{layer}/{u}"


def head(i):
    return f"{'V' if i < 240 else 'E'}{i % 240 // 15}/{i % 15}"


def cosine(a, b):
    return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-15))


def report():
    rr = rows()
    records = [
        json.loads(s) for s in (ROOT / "episodes.jsonl").read_text().splitlines()
    ]
    f = split_mask(rr)
    assert len(rr) == 2400 and len(records) == 240
    w = np.load(ROOT / "writers.npz")
    lines = []

    def line(s=""):
        lines.append(s)

    def table(names):
        line("| " + " | ".join(names) + " |")
        line("|" + "---|" * len(names))

    def row(*values):
        line("| " + " | ".join(map(str, values)) + " |")

    line("## Recordings")
    line()
    table(
        [
            "Suite",
            "Episodes",
            "Successes",
            "Raw replans",
            "Sampled",
            "Fit",
            "Generalization",
        ]
    )
    for suite in sorted(set(r["suite"] for r in rr)):
        e = [a for a in records if a["suite"] == suite]
        r = [a for a in rr if a["suite"] == suite]
        row(
            suite,
            len(e),
            sum(x["success"] for x in e),
            sum(x["chunks"] for x in e),
            len(r),
            split_mask(r).sum(),
            sum(x["split"] == "test" for x in r),
        )
    line()
    line(
        f"Total {len(records)} episodes, {sum(x['success'] for x in records)} successes, "
        f"{sum(e['chunks'] for e in records):,} raw replans, {len(rr):,} sampled replans. "
        f"Fit {int(f.sum())}, separate M2 screen {sum(r['m2_validation'] for r in rr)}, "
        f"generalization {sum(r['split'] == 'test' for r in rr)}."
    )
    line()
    table(
        ["Phase", "Fit", "M2 screen", "Generalization", "Writer fit", "Ablation check"]
    )
    checks = {}
    for p in PHASES:
        r = [x for x in rr if x["phase"] == p]
        z = np.load(ROOT / "checks" / (p + ".npz"))
        assert all(rr[i]["split"] == "test" and rr[i]["phase"] == p for i in z["ids"])
        checks[p] = z
        row(
            p,
            split_mask(r).sum(),
            sum(x["m2_validation"] for x in r),
            sum(x["split"] == "test" for x in r),
            int((w["phase"] == p).sum()),
            len(z["ids"]),
        )
    line()
    line("## Leading natural writers and finite deletions")
    line()
    line(
        "V and E denote VLM and expert. All layer/unit ids are zero-based. Rank by mean absolute gradient × activation on fit observations. Values are in native E42 units. Fit SE describes the signed mean across replans. Test prediction and test effect are mean absolute changes in the named feature after deleting the leading column. The final two columns compare the four highest-ranked deletions together with four random columns from the same layers. The test set never chooses the units."
    )
    line()
    table(
        [
            "Phase",
            "Feature",
            "Layer/unit",
            "Fit abs",
            "Signed ± SE",
            "Test prediction",
            "Test effect",
            "Top 4",
            "Random 4",
        ]
    )
    metrics = []
    for p, z in checks.items():
        rank = w[p + "_contribution_abs_mean"]
        mean = w[p + "_contribution_mean"]
        se = w[p + "_contribution_stderr"]
        for j, feat in enumerate(FEATURES):
            u = int(z[f"unit{j}_ids"][0])
            assert np.isclose(rank[u, j], rank[:, j].max())

            def val(key):
                return abs(z[key][:, j]).mean()

            row(
                p,
                feat,
                neuron(u),
                f"{rank[u, j]:.4g}",
                f"{mean[u, j]:.3g} ± {se[u, j]:.2g}",
                *(
                    f"{val(k):.4g}"
                    for k in (
                        f"unit{j}_pred",
                        f"unit{j}_delta",
                        f"group{j}_delta",
                        f"control{j}_delta",
                    )
                ),
            )
            metrics.append(
                [
                    val(f"unit{j}_pred"),
                    val(f"unit{j}_delta"),
                    val(f"group{j}_delta"),
                    val(f"control{j}_delta"),
                    cosine(z[f"unit{j}_pred"] / SCALE, z[f"unit{j}_delta"] / SCALE),
                    cosine(z[f"group{j}_pred"] / SCALE, z[f"group{j}_delta"] / SCALE),
                ]
            )
    m = np.array(metrics)
    line()
    line(
        f"The top four beat their size-matched controls on the target magnitude in {(m[:, 2] > m[:, 3]).sum()}/32 comparisons. "
        f"Median flattened cosine across all eight command-normalized features was {np.median(m[:, 4]):.3f} for singles and "
        f"{np.median(m[:, 5]):.3f} for groups. The 32 rankings share test observations and can select the same neuron."
    )
    line()
    line("## Readers")
    line()
    line(
        "Rank by discovery cross-validation. AUC applies to binary indicators and R² to continuous labels. Test values use the same neuron with train-fitted orientation or slope. A dash means there was no test class contrast. The adjusted column uses residualized discovery folds for state and event labels, task-family folds for semantic labels and paired concordance for wording."
    )
    line()
    table(["Label", "Layer/unit", "CV", "Adjusted", "Test"])
    d = np.load(ROOT / "readers.npz")

    def fmt(v):
        return f"{v:.3f}" if np.isfinite(v) else "—"

    for key in ["wording", *d["continuous"], *d["binary"]]:
        best = readers(key, min_auc=-np.inf, n=1)
        if not best:
            row(key, "—", "—", "—", "—")
            continue
        e = best[0]
        from .atlas import index

        u = index(*e["site"])
        if key == "wording":
            adjusted = d["word_paired"][u]
        elif key in d["continuous"]:
            adjusted = d["within_r2"][d["continuous"].tolist().index(key), u]
        else:
            j = d["binary"].tolist().index(key)
            adjusted = d["within_auc" if j < 3 else "family_auc"][j, u]
        row(key, neuron(u), fmt(e["cv"]), fmt(adjusted), fmt(e["test"]))
    line()
    line("### Reader ablation checks")
    line()
    line(
        "Each entry is the mean absolute E42 change in command units on 32 reserved observations. One layer-matched random column was used for each control. This checks overall action sensitivity. It does not identify which label the neuron transmits."
    )
    line()
    table(["Reader", "Unit", "Effect", "Control unit", "Control effect"])
    with np.load(ROOT / "checks" / "readers.npz") as d:
        for label, u, k, a, b in zip(
            d["labels"], d["units"], d["controls"], d["delta"], d["random_delta"]
        ):
            row(
                label,
                neuron(u),
                f"{abs(a / SCALE).mean():.5f}",
                neuron(k),
                f"{abs(b / SCALE).mean():.5f}",
            )
    line()
    line("## Leading heads and sibling groups")
    line()
    line(
        "Rank within stack by fit mean absolute E42 contribution in command units, averaged across features. Delete one O block or the three sibling blocks together. Test magnitude is the mean absolute change across examples and standardized features. Cosine compares the full flattened predicted and actual change vectors."
    )
    line()
    table(["Phase", "Block", "Query head(s)", "Test magnitude", "Cosine"])
    for p, z in checks.items():
        for g in ("head0", "head1", "kv0", "kv1"):
            row(
                p,
                "group" if g.startswith("kv") else "single",
                ", ".join(head(i) for i in z[g + "_ids"]),
                f"{abs(z[g + '_delta'] / SCALE).mean():.4f}",
                f"{cosine(z[g + '_pred'] / SCALE, z[g + '_delta'] / SCALE):.3f}",
            )
    line()
    line("## Flow timing")
    line()
    line(
        "Percentage of absolute phase-mean expert grip contributions in the final four flow steps and first ten action tokens. Cancellation within a phase can hide heterogeneous effects."
    )
    line()
    table(["Phase", "Steps 6–9 of 0–9", "Tokens 0–9 of 0–49"])
    for p in PHASES:
        x = abs(w["flow_" + p][..., 6])
        row(
            p,
            f"{100 * x[6:].sum() / x.sum():.1f}%",
            f"{100 * x[:, 0].sum() / x.sum():.1f}%",
        )
    energy = sum(
        np.load(f)["dct_energy"].sum(0) for f in sorted((ROOT / "grad").glob("*.npz"))
    )
    line()
    line(
        "Across expert heads, the first three DCT modes account for these fractions of source-specific pre-O output energy."
    )
    line()
    table(["Agentview", "Wrist", "Language", "State", "Actions"])
    row(
        *(
            f"{100 * v:.2f}%"
            for v in energy[:, :, :3].sum((0, 2)) / energy[:, :, 3].sum(0)
        )
    )
    return "\n".join(lines) + "\n"


def roles():
    """Dominant attention and action source, plus feature and absolute scale."""
    from .attribute import SEGMENTS
    from .dataset import atomic_npz

    w = np.load(ROOT / "writers.npz")
    result = dict(phases=(*PHASES, "all"), segments=SEGMENTS, features=FEATURES)
    for group in (False, True):
        name = "kv" if group else "head"
        result[name + "_mass"] = []
        result[name + "_source"] = []
        result[name + "_effect"] = []
        for j, p in enumerate((*PHASES, "all")):
            mass = w[p + "_mass"]
            if group:
                mass = mass.reshape(160, 3, 5).mean(1)
            seg = w["kv_segment_abs_mean"][j] if group else w[p + "_segment_abs_mean"]
            mag = w["kv_head_abs_mean"][j] if group else w[p + "_head_abs_mean"]
            result[name + "_mass"].append(mass)
            result[name + "_source"].append((seg / SCALE).mean(-1))
            result[name + "_effect"].append(mag / SCALE)
        for suffix in ("mass", "source", "effect"):
            key = name + "_" + suffix
            a = np.asarray(result[key])
            result[key + "_top"] = np.where(a.max(-1) > 0, a.argmax(-1), -1)
    atomic_npz(ROOT / "roles.npz", **result)


if __name__ == "__main__":
    roles()
    text = report()
    (ROOT / "TABLES.md").write_text(text)
    print(text)
