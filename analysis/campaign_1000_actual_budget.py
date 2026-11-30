"""Reprice the selected 1,000/1,000 cohort with the established DFT cost model."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/2026-11-24-campaign-1000-progress"
OLD = ROOT / "artifacts/datasets/zinc-instock/2026-11-05/v15-fixed40-004826"
NEW = ROOT / "reports/2026-11-22-selected-substrate-report-stereo-audited/molecules.csv"
OLD_ESTIMATE = ROOT / "reports/2026-11-21-substrate-cutoff-cost-sweep/estimate.json"
OLD_COST = ROOT / "reports/2026-11-21-substrate-cutoff-product1-gxtb-hpc-only/hpc-product1-costs.csv"
GAUSSIAN_FITS = ROOT / "reports/2026-11-21-substrate-g16-cost-scaling/fits.json"
ORCA_FIT = ROOT / "reports/2026-11-21-substrate-to-campaign-cost-reasoning/bohr-orca-fit.json"


def histograms() -> tuple[dict[str, Counter[int]], dict[str, Counter[int]]]:
    old = {}
    new = {}
    for role, cap, expected in (("ene", 34, 2000), ("diene", 30, 5000)):
        old_rows = list(csv.DictReader((OLD / f"selected-{role}.csv").open()))
        if len(old_rows) != expected:
            raise ValueError("Old selected cohort size changed")
        old_hist: Counter[int] = Counter()
        for row in old_rows:
            mol = Chem.MolFromSmiles(row["isomeric_smiles"])
            if mol is None or mol.GetNumHeavyAtoms() > cap:
                raise ValueError("Invalid old substrate")
            old_hist[Chem.AddHs(mol).GetNumAtoms()] += 1
        old[role] = old_hist
    rows = list(csv.DictReader(NEW.open()))
    if len(rows) != 2000:
        raise ValueError("Final selected cohort is not 2,000")
    for role, cap in (("ene", 34), ("diene", 30)):
        selected = [row for row in rows if row["role"] == role]
        if len(selected) != 1000:
            raise ValueError("Final selected role count changed")
        new_hist: Counter[int] = Counter()
        for row in selected:
            if int(row["heavy_atom_count"]) > cap:
                raise ValueError("Final selected heavy-atom cap changed")
            new_hist[int(row["total_atom_count"])] += 1
        new[role] = new_hist
    return old, new


def moment(hist: dict[str, Counter[int]], exponent: float) -> float:
    return sum(
        ec * dc * (en + dn) ** exponent
        for en, ec in hist["ene"].items()
        for dn, dc in hist["diene"].items()
    ) / (sum(hist["ene"].values()) * sum(hist["diene"].values()))


def estimate() -> dict:
    old, new = histograms()
    source = json.loads(OLD_ESTIMATE.read_text())
    reference = next(x for x in source["cutoffs"] if x["cutoff"] == 34)[
        "scenarios"
    ]["selected_subset"]
    old_mean = moment(old, 1)
    if abs(old_mean - reference["mean_pair_atoms"]) > 0.001:
        raise ValueError("Historical pair atom mean did not reconcile")
    cost = next(
        row for row in csv.DictReader(OLD_COST.open()) if row["heavy_atom_cap"] == "34"
    )
    gaussian_exponents = {
        row["platform"]: row["exponent"]
        for row in json.loads(GAUSSIAN_FITS.read_text())
        if row["predictor"] == "atoms"
    }
    orca_exponent = json.loads(ORCA_FIT.read_text())["exponent"]
    orca_ratio = moment(new, orca_exponent) / moment(old, orca_exponent)
    result = {
        "method": "Exact final selected pair atom histograms; historical calibrated DFT stage models; one product per path and ten TS conformers per path.",
        "source_selection": str(NEW.relative_to(ROOT)),
        "old_pair_mean_atoms": old_mean,
        "new_pair_mean_atoms": moment(new, 1),
        "selected_atom_histograms": {
            role: {str(k): v for k, v in sorted(new[role].items())}
            for role in ("ene", "diene")
        },
        "scenario": {},
        "limits": [
            "The substrate component remains the prior equal-cap-34 proxy scaled by 2,000/7,000; the final diene cap is 30.",
            "One ORCA single point is budgeted per planned TS and product even though actual frequency acceptance gates lower the count.",
            "The Bohr efficiency scenario uses the same 0.04 CNY/core-hour accounting rate, not the platform invoice.",
            "DPA GPU inference/optimization is outside this Gaussian DFT cost model.",
        ],
    }
    for platform, prefix in (("HPC", ""), ("Bohr", "bohr_")):
        g_ratio = moment(new, gaussian_exponents[platform]) / moment(
            old, gaussian_exponents[platform]
        )
        base = reference["platform"][platform]
        substrate = float(cost[f"{prefix}substrate_core_hours"]) * 2 / 7
        scenarios = {}
        for ts in (100_000, 200_000):
            paths = ts // 10
            parts = {
                "substrate": substrate,
                "ts_gaussian": base["ts_g16_core_hours"] * g_ratio * ts / 1_000_000,
                "ts_orca": base["ts_orca_core_hours"] * orca_ratio * ts / 1_000_000,
                "product_gaussian": base["product_g16_core_hours"] * g_ratio * paths / 1_000_000,
                "product_orca": base["product_orca_core_hours"] * orca_ratio * paths / 1_000_000,
            }
            scenarios[str(ts)] = {
                "ts_conformers": ts,
                "paths": paths,
                "parts_core_hours": parts,
                "total_core_hours": sum(parts.values()),
                "total_cny_at_0_04": 0.04 * sum(parts.values()),
                "weeks_at_400k_hpc_core_hours": sum(parts.values()) / 400_000,
                "mean_concurrent_cores_90d": sum(parts.values()) / (90 * 24),
            }
        result["scenario"][platform] = {
            "gaussian_moment_ratio": g_ratio,
            "orca_moment_ratio": orca_ratio,
            "cases": scenarios,
        }
    return result


def plot(result: dict) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })
    colors = {
        "substrate": "#a9b4bd",
        "ts_gaussian": "#3e6d9c",
        "ts_orca": "#85adce",
        "product_gaussian": "#cb875d",
        "product_orca": "#e6baa0",
    }
    labels = {
        "substrate": "Substrate G16 + ORCA",
        "ts_gaussian": "TS G16 Opt + Freq",
        "ts_orca": "TS ORCA SP",
        "product_gaussian": "Product G16 Opt + Freq",
        "product_orca": "Product ORCA SP",
    }
    fig, ax = plt.subplots(figsize=(7.2, 3.5), layout="constrained")
    items = [
        (platform, ts)
        for platform in ("HPC", "Bohr")
        for ts in ("100000", "200000")
    ]
    bottoms = [0.0] * len(items)
    for key in colors:
        values = [
            result["scenario"][platform]["cases"][ts]["parts_core_hours"][key]
            / 1_000_000
            for platform, ts in items
        ]
        ax.bar(
            range(len(items)), values, bottom=bottoms, width=0.62,
            color=colors[key], label=labels[key],
        )
        bottoms = [a + b for a, b in zip(bottoms, values, strict=True)]
    ax.set_xticks(range(len(items)), [
        f"{platform}\n{int(ts) // 1000}k TS" for platform, ts in items
    ])
    ax.set_ylabel("Projected core-hours (million)")
    ax.set_title("Selected 1,000/1,000 substrates: full DFT campaign")
    ax.legend(ncol=3, fontsize=7, loc="upper left")
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    for x, value in enumerate(bottoms):
        ax.text(x, value + 0.35, f"{value:.1f} M", ha="center", fontsize=7)
    fig.savefig(OUT / "actual-selection-dft-budget.png", dpi=240)
    fig.savefig(OUT / "actual-selection-dft-budget.svg")
    fig.savefig(OUT / "actual-selection-dft-budget.pdf")
    plt.close(fig)


def pair_heavy_atom_cost_distribution(result: dict) -> None:
    """Allocate pathway DFT cost over the actual pair heavy-atom distribution."""
    source = json.loads(OLD_ESTIMATE.read_text())
    reference = next(x for x in source["cutoffs"] if x["cutoff"] == 34)[
        "scenarios"
    ]["selected_subset"]
    fits = {
        row["platform"]: row["exponent"]
        for row in json.loads(GAUSSIAN_FITS.read_text())
        if row["predictor"] == "atoms"
    }
    orca_exponent = json.loads(ORCA_FIT.read_text())["exponent"]
    old_atom_hist, _new_atom_hist = histograms()
    old_rows = {
        role: list(csv.DictReader((OLD / f"selected-{role}.csv").open()))
        for role in ("ene", "diene")
    }
    new_rows = list(csv.DictReader(NEW.open()))
    cohorts: dict[str, dict[str, Counter[tuple[int, int]]]] = {}
    for name, rows_by_role in (
        ("old", old_rows),
        ("selected", {role: [row for row in new_rows if row["role"] == role]
                      for role in ("ene", "diene")}),
    ):
        cohorts[name] = {}
        for role, rows in rows_by_role.items():
            hist: Counter[tuple[int, int]] = Counter()
            for row in rows:
                if name == "old":
                    mol = Chem.MolFromSmiles(row["isomeric_smiles"])
                    if mol is None:
                        raise ValueError("Invalid old selected substrate")
                    heavy, atoms = mol.GetNumHeavyAtoms(), Chem.AddHs(mol).GetNumAtoms()
                else:
                    heavy, atoms = int(row["heavy_atom_count"]), int(row["total_atom_count"])
                hist[(heavy, atoms)] += 1
            cohorts[name][role] = hist

    scenarios = (
        ("old", "HPC", 1_000_000, 100_000, "Original 2,000/5,000; 1m TS"),
        ("selected", "HPC", 100_000, 10_000, "Selected 1,000/1,000; 100k TS"),
        ("selected", "HPC", 200_000, 20_000, "Selected 1,000/1,000; 200k TS"),
    )
    stage_keys = ("ts_gaussian", "ts_orca", "product_gaussian", "product_orca")
    records = []
    for cohort, platform, ts, paths, label in scenarios:
        hist = cohorts[cohort]
        denominator = sum(hist["ene"].values()) * sum(hist["diene"].values())
        base = reference["platform"][platform]
        g_power, o_power = fits[platform], orca_exponent
        g_moment = moment(old_atom_hist, g_power)
        o_moment = moment(old_atom_hist, o_power)
        bins: dict[int, dict[str, float]] = {}
        for (eh, en), ec in hist["ene"].items():
            for (dh, dn), dc in hist["diene"].items():
                heavy, atoms = eh + dh, en + dn
                probability = ec * dc / denominator
                row = bins.setdefault(heavy, {"pair_probability": 0.0,
                                              **{key: 0.0 for key in stage_keys}})
                row["pair_probability"] += probability
                g_weight = probability * atoms ** g_power / g_moment
                o_weight = probability * atoms ** o_power / o_moment
                row["ts_gaussian"] += base["ts_g16_core_hours"] * ts / 1_000_000 * g_weight
                row["ts_orca"] += base["ts_orca_core_hours"] * ts / 1_000_000 * o_weight
                row["product_gaussian"] += base["product_g16_core_hours"] * paths / 1_000_000 * g_weight
                row["product_orca"] += base["product_orca_core_hours"] * paths / 1_000_000 * o_weight
        for heavy, row in sorted(bins.items()):
            records.append({"cohort": cohort, "platform": platform,
                            "ts_conformers": ts, "paths": paths,
                            "pair_heavy_atoms": heavy, **row})
        expected = (result["scenario"][platform]["cases"][str(ts)]["parts_core_hours"]
                    if cohort == "selected" else {
                        "ts_gaussian": base["ts_g16_core_hours"],
                        "ts_orca": base["ts_orca_core_hours"],
                        "product_gaussian": base["product_g16_core_hours"] * 0.1,
                        "product_orca": base["product_orca_core_hours"] * 0.1,
                    })
        for key in stage_keys:
            if abs(sum(row[key] for row in bins.values()) - expected[key]) > 1.0:
                raise ValueError(f"Pair distribution did not reconcile: {label}, {key}")

    with (OUT / "pair-heavy-atom-projected-cost.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    colors = {"ts_gaussian": "#3e6d9c", "ts_orca": "#85adce",
              "product_gaussian": "#cb875d", "product_orca": "#e6baa0"}
    names = {"ts_gaussian": "TS Gaussian", "ts_orca": "TS ORCA",
             "product_gaussian": "Product Gaussian", "product_orca": "Product ORCA"}
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.1), sharex=True, layout="constrained")
    for ax, (cohort, _platform, ts, _paths, title) in zip(axes, scenarios, strict=True):
        selected = [row for row in records if row["cohort"] == cohort and row["ts_conformers"] == ts]
        aggregated: dict[int, dict[str, float]] = {}
        for row in selected:
            center = 2 * (row["pair_heavy_atoms"] // 2) + 1
            target = aggregated.setdefault(center, {"pair_probability": 0.0,
                                                    **{key: 0.0 for key in stage_keys}})
            for key in target:
                target[key] += row[key]
        xs = sorted(aggregated)
        bottom = [0.0] * len(xs)
        for key in stage_keys:
            values = [aggregated[x][key] * 0.04 / 10_000 for x in xs]
            ax.bar(xs, values, bottom=bottom, width=1.8, color=colors[key],
                   label=names[key], linewidth=0)
            bottom = [a + b for a, b in zip(bottom, values, strict=True)]
        other = ax.twinx()
        other.plot(xs, [aggregated[x]["pair_probability"] * 100 for x in xs],
                   color="#333840", linewidth=1.15, label="Pair frequency")
        other.set_ylabel("Pair frequency (%)", color="#333840")
        other.tick_params(axis="y", colors="#333840")
        ax.set_ylabel("Projected cost (10k CNY)")
        ax.set_title(f"{title} · pathway stages {sum(bottom):.1f} × 10k CNY",
                     loc="left", fontsize=8.5)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("Ene + diene heavy atoms (two-atom bins)")
    axes[0].legend(ncol=4, loc="upper left", fontsize=6.5,
                   bbox_to_anchor=(0, 0.98))
    fig.savefig(OUT / "pair-heavy-atom-projected-cost.png", dpi=300)
    fig.savefig(OUT / "pair-heavy-atom-projected-cost.svg")
    fig.savefig(OUT / "pair-heavy-atom-projected-cost.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    summary = estimate()
    (OUT / "actual-selection-dft-budget.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    plot(summary)
    pair_heavy_atom_cost_distribution(summary)
