"""Select and plot representative raw RitS structures by reaction size."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw, rdDepictor

RDLogger.DisableLog("rdApp.*")
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                     "pdf.fonttype": 42, "font.size": 8})

MODELS = ("zero-shot", "epoch213", "combined-current")
MODEL_TITLES = ("Zero-shot", "First eight rounds · epoch 213",
                "DPA + DFT GT · epoch 250")
STATUSES = ("success", "failure")
ELEMENT_COLORS = {"C": "#414c5c", "N": "#326ad0", "O": "#e24b4b",
                  "S": "#dca600", "F": "#4eac72", "Cl": "#4eac72",
                  "P": "#ae69b5", "Br": "#a76844", "I": "#9156a0"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def route_bin(route: dict[str, str], dimension: str) -> str:
    if dimension == "total":
        return route["atom_bin"]
    count = int(route["heavy_atom_count"])
    lower = count // 10 * 10
    return f"{lower}-{lower + 9}"


def failure_reason(row: dict[str, str], forming: list[float]) -> str:
    if row["error"]:
        return "malformed output"
    if row["finite"] != "True":
        return "nonfinite coordinates"
    if row["stereo_pass"] != "True":
        return "stereochemistry"
    if row["geometry_intact"] != "True":
        return "persistent heavy bond"
    if any(distance < 2.0 for distance in forming):
        return "forming bond <2.0 Å"
    if any(distance > 3.5 for distance in forming):
        return "forming bond >3.5 Å"
    raise ValueError("A successful row was classified as a failure")


def select_cases(run: Path, output: Path) -> None:
    routes = {int(row["test_index"]): row
              for row in read_csv(run / "selected-routes.csv")}
    if len(routes) != 100 or set(routes) != set(range(100)):
        raise ValueError("Expected 100 distinct indexed reactions")
    pools: dict[tuple[str, str, str, str], list[dict[str, object]]] = defaultdict(list)
    coverage = Counter()
    with gzip.open(run / "samples.csv.gz", "rt", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            model, index, seed = row["model"], int(row["test_index"]), int(row["seed"])
            if model not in MODELS or index not in routes or seed not in range(100):
                raise ValueError("Unexpected model, route, or seed")
            coverage[(model, index, seed)] += 1
            forming = (json.loads(row["forming_bond_distances_A"])
                       if row["forming_bond_distances_A"] else [])
            success = (row["geometry_intact"] == "True" and len(forming) == 2
                       and all(2.0 <= distance <= 3.5 for distance in forming))
            status = "success" if success else "failure"
            reason = "" if success else failure_reason(row, forming)
            item: dict[str, object] = {
                "model": model, "index": index, "seed": seed, "row": row,
                "route": routes[index], "forming": forming, "reason": reason,
            }
            for dimension in ("total", "heavy"):
                pools[(dimension, route_bin(routes[index], dimension),
                       model, status)].append(item)
    if len(coverage) != 30000 or any(count != 1 for count in coverage.values()):
        raise ValueError("The sample table must contain 100 matched seeds per route and model")

    selected: list[dict[str, object]] = []
    for dimension in ("total", "heavy"):
        bins = sorted({route_bin(route, dimension) for route in routes.values()},
                      key=lambda label: int(label.split("-")[0]))
        for atom_bin in bins:
            for model in MODELS:
                bin_total = sum(len(pools[(dimension, atom_bin, model, status)])
                                for status in STATUSES)
                for status in STATUSES:
                    candidates = pools[(dimension, atom_bin, model, status)]
                    chosen = candidates
                    modal_reason = ""
                    if status == "failure" and candidates:
                        reasons = Counter(str(item["reason"]) for item in candidates)
                        modal_reason = min(reasons, key=lambda reason: (-reasons[reason], reason))
                        chosen = [item for item in candidates if item["reason"] == modal_reason]
                    entry: dict[str, object] = {
                        "dimension": dimension, "atom_bin": atom_bin,
                        "model": model, "status": status,
                        "status_samples": len(candidates), "bin_samples": bin_total,
                        "modal_failure_reason": modal_reason,
                        "test_index": "", "seed": "", "atom_count": "",
                        "heavy_atom_count": "", "pair_id": "", "ene_smiles": "",
                        "diene_smiles": "", "mapped_reaction_smiles": "",
                        "forming_bond_distances_A": "", "max_heavy_radius_A": "",
                        "failure_reason": "", "output_xyz": "",
                    }
                    if chosen:
                        atom_median = statistics.median(
                            int(item["route"]["atom_count" if dimension == "total"
                                              else "heavy_atom_count"]) for item in chosen
                        )
                        formed = [max(item["forming"]) for item in chosen if item["forming"]]
                        forming_median = statistics.median(formed) if formed else 0.0
                        radii = [float(item["row"]["max_heavy_radius_A"])
                                 for item in chosen if item["row"]["max_heavy_radius_A"]]
                        radius_median = statistics.median(radii) if radii else 0.0

                        atom_field = ("atom_count" if dimension == "total"
                                      else "heavy_atom_count")

                        def rank(item: dict[str, object], *, field: str = atom_field,
                                 atom_target: float = atom_median,
                                 forming_target: float = forming_median,
                                 radius_target: float = radius_median) -> tuple[float, ...]:
                            route = item["route"]
                            sample = item["row"]
                            atom_count = int(route[field])
                            radius = (float(sample["max_heavy_radius_A"])
                                      if sample["max_heavy_radius_A"] else 1e9)
                            forming_max = max(item["forming"]) if item["forming"] else 1e9
                            return (abs(atom_count - atom_target),
                                    abs(forming_max - forming_target),
                                    abs(radius - radius_target),
                                    int(item["index"]), int(item["seed"]))

                        winner = min(chosen, key=rank)
                        route, sample = winner["route"], winner["row"]
                        entry.update({
                            "test_index": winner["index"], "seed": winner["seed"],
                            "atom_count": route["atom_count"],
                            "heavy_atom_count": route["heavy_atom_count"],
                            "pair_id": route["pair_id"],
                            "ene_smiles": route["ene_smiles"],
                            "diene_smiles": route["diene_smiles"],
                            "mapped_reaction_smiles": route["mapped_reaction_smiles"],
                            "forming_bond_distances_A": json.dumps(winner["forming"]),
                            "max_heavy_radius_A": sample["max_heavy_radius_A"],
                            "failure_reason": winner["reason"],
                            "output_xyz": sample["output_xyz"],
                        })
                    selected.append(entry)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "selected-cases.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    paths = sorted({str(row["output_xyz"]) for row in selected if row["output_xyz"]})
    (output / "xyz-file-list.txt").write_text("\n".join(paths) + "\n")
    print(json.dumps({"panels": len(selected), "selected_xyz": len(paths),
                      "empty_success_panels": sum(row["status"] == "success"
                                                  and not row["output_xyz"] for row in selected)},
                     indent=2))


def read_xyz(path: Path) -> tuple[list[str], np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    count = int(lines[0])
    if len(lines) != count + 2:
        raise ValueError(f"Malformed XYZ: {path}")
    symbols, coordinates = [], []
    for line in lines[2:]:
        fields = line.split()
        if len(fields) < 4:
            raise ValueError(f"Malformed coordinate row: {path}")
        symbols.append(fields[0])
        coordinates.append([float(value) for value in fields[1:4]])
    xyz = np.asarray(coordinates, dtype=float)
    if xyz.shape != (count, 3) or not np.isfinite(xyz).all():
        raise ValueError(f"Invalid coordinates: {path}")
    return symbols, xyz


def bonds(molecule: Chem.Mol) -> set[tuple[int, int]]:
    return {
        tuple(sorted((bond.GetBeginAtom().GetAtomMapNum() - 1,
                      bond.GetEndAtom().GetAtomMapNum() - 1)))
        for bond in molecule.GetBonds()
        if bond.GetBeginAtom().GetAtomicNum() > 1
        and bond.GetEndAtom().GetAtomicNum() > 1
    }


def substrate_image(row: dict[str, str]) -> np.ndarray:
    molecules = []
    for field in ("ene_smiles", "diene_smiles"):
        molecule = Chem.MolFromSmiles(row[field])
        if molecule is None:
            raise ValueError(f"Invalid substrate SMILES: {row[field]}")
        rdDepictor.Compute2DCoords(molecule)
        molecules.append(molecule)
    image = Draw.MolsToGridImage(molecules, molsPerRow=2,
                                subImgSize=(330, 165), legends=["ene", "diene"])
    return np.asarray(image)


def plot_xyz(axis: object, row: dict[str, str], xyz_root: Path) -> None:
    relative = Path(row["output_xyz"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Unsafe XYZ path")
    symbols, xyz = read_xyz(xyz_root / relative)
    reactant_text, product_text = row["mapped_reaction_smiles"].split(">>")
    params = Chem.SmilesParserParams()
    params.removeHs = False
    reactant = Chem.MolFromSmiles(reactant_text, params)
    product = Chem.MolFromSmiles(product_text, params)
    if reactant is None or product is None:
        raise ValueError("Invalid mapped reaction")
    expected = {atom.GetAtomMapNum() - 1: atom.GetSymbol() for atom in reactant.GetAtoms()}
    if len(expected) != len(symbols) or any(expected[index] != symbol
                                           for index, symbol in enumerate(symbols)):
        raise ValueError(f"XYZ element order differs from mapped reaction: {relative}")
    reactant_bonds, product_bonds = bonds(reactant), bonds(product)
    forming = product_bonds - reactant_bonds
    if len(forming) != 2:
        raise ValueError(f"Expected two forming bonds: {relative}")
    measured = [float(np.linalg.norm(xyz[first] - xyz[second]))
                for first, second in sorted(forming)]
    recorded = json.loads(row["forming_bond_distances_A"])
    if not np.allclose(measured, recorded, atol=1e-4):
        raise ValueError(f"Selected XYZ disagrees with recorded forming distances: {relative}")
    heavy = [index for index, symbol in enumerate(symbols) if symbol != "H"]
    for first, second in reactant_bonds:
        axis.plot(*xyz[[first, second]].T, color="#8493a5", lw=0.7, alpha=0.7)
    for first, second in forming:
        axis.plot(*xyz[[first, second]].T, color="#e28a26", lw=1.5, ls="--")
    for index in heavy:
        axis.scatter(*xyz[index], color=ELEMENT_COLORS.get(symbols[index], "#777777"),
                     s=14, depthshade=False)
    cloud = xyz[heavy]
    center = cloud.mean(axis=0)
    radius = max(1.0, float(np.ptp(cloud, axis=0).max()) * 0.55)
    for coordinate, setter in zip(center, (axis.set_xlim, axis.set_ylim,
                                           axis.set_zlim), strict=True):
        setter(coordinate - radius, coordinate + radius)
    axis.set_box_aspect((1, 1, 1))
    axis.view_init(elev=17, azim=-56)
    axis.tick_params(labelsize=5, pad=0)
    axis.set_facecolor("#f9fbfd")


def render_page(rows: list[dict[str, str]], atom_bin: str,
                dimension: str, xyz_root: Path) -> plt.Figure:
    title = ("Total mapped atoms" if dimension == "total" else
             "Heavy atoms (H excluded)")
    reactions = int(rows[0]["bin_samples"]) // 100
    fig = plt.figure(figsize=(15.2, 11.3), facecolor="white")
    grid = fig.add_gridspec(2, 3, left=0.025, right=0.985, top=0.86,
                            bottom=0.075, wspace=0.08, hspace=0.28)
    for column, model in enumerate(MODELS):
        fig.text((column + 0.5) / 3, 0.915, MODEL_TITLES[column],
                 ha="center", va="center", fontsize=12, weight="bold")
        for row_number, status in enumerate(STATUSES):
            row = next(item for item in rows if item["model"] == model
                       and item["status"] == status)
            subgrid = grid[row_number, column].subgridspec(
                2, 1, height_ratios=(3.15, 1.0), hspace=0.09,
            )
            label_color = "#137d73" if status == "success" else "#bd6247"
            if not row["output_xyz"]:
                axis = fig.add_subplot(subgrid[0])
                axis.axis("off")
                axis.text(0.5, 0.5, "No qualifying sample",
                          ha="center", va="center", fontsize=12, color="#697588")
                lower = fig.add_subplot(subgrid[1])
                lower.axis("off")
                axis.set_title(f"{status.upper()} · 0/{row['bin_samples']} samples",
                               fontsize=9.5, color=label_color, pad=5)
                continue
            axis = fig.add_subplot(subgrid[0], projection="3d")
            plot_xyz(axis, row, xyz_root)
            formed = json.loads(row["forming_bond_distances_A"])
            reason = f" · {row['failure_reason']}" if status == "failure" else ""
            axis.set_title(
                f"{status.upper()} · {row['status_samples']}/{row['bin_samples']} samples{reason}\n"
                f"route {int(row['test_index']):03d}, seed {int(row['seed']):02d} · "
                f"forming {formed[0]:.2f}, {formed[1]:.2f} Å",
                fontsize=8.2, color=label_color, pad=5,
            )
            lower = fig.add_subplot(subgrid[1])
            lower.imshow(substrate_image(row))
            lower.set_axis_off()
    fig.suptitle(f"{title} {atom_bin} · {reactions} pair-disjoint reactions",
                 fontsize=15, y=0.985)
    fig.text(0.5, 0.036,
             "Raw unoptimized XYZ · axes in Å with independent scales · gray: reactant heavy bonds · "
             "orange dashed: two forming bonds · 2D: ene and diene graphs",
             ha="center", fontsize=8, color="#465369")
    fig.text(0.5, 0.016,
             "Success: finite coordinates, native stereo, persistent heavy bonds 0.7–3.0 Å, "
             "and both forming bonds 2.0–3.5 Å. Examples are descriptive, not optimized TSs.",
             ha="center", fontsize=7.6, color="#465369")
    return fig


def render(cases: Path, xyz_root: Path, output: Path) -> None:
    rows = read_csv(cases)
    if len(rows) != 90:
        raise ValueError("Expected 90 model/status/bin panels for both dimensions")
    output.mkdir(parents=True, exist_ok=True)
    for dimension in ("total", "heavy"):
        bins = sorted({row["atom_bin"] for row in rows if row["dimension"] == dimension},
                      key=lambda label: int(label.split("-")[0]))
        directory = output / dimension
        directory.mkdir(exist_ok=True)
        with PdfPages(output / f"{dimension}-atom-representatives.pdf") as book:
            for atom_bin in bins:
                group = [row for row in rows if row["dimension"] == dimension
                         and row["atom_bin"] == atom_bin]
                if len(group) != 6:
                    raise ValueError(f"Incomplete panels for {dimension} {atom_bin}")
                figure = render_page(group, atom_bin, dimension, xyz_root)
                stem = directory / f"{atom_bin}-representatives"
                figure.savefig(stem.with_suffix(".png"), dpi=190)
                figure.savefig(stem.with_suffix(".svg"))
                figure.savefig(stem.with_suffix(".pdf"))
                book.savefig(figure)
                plt.close(figure)
                print(f"Rendered {dimension} {atom_bin}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    select = subparsers.add_parser("select")
    select.add_argument("--run", type=Path, required=True)
    select.add_argument("--output", type=Path, required=True)
    plot = subparsers.add_parser("render")
    plot.add_argument("--cases", type=Path, required=True)
    plot.add_argument("--xyz-root", type=Path, required=True)
    plot.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "select":
        select_cases(args.run, args.output)
    else:
        render(args.cases, args.xyz_root, args.output)


if __name__ == "__main__":
    main()
