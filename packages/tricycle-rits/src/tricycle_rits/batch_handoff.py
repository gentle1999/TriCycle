"""Reduce native batch pipeline results to one audited TS guess per route."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any

from .full_training import _molecules, _xyz_elements


def select_route_minima(routes_csv: Path, pipeline_dir: Path, output: Path,
                        start: int, end: int) -> dict[str, Any]:
    """Preserve failed routes; never replace missing ranking with an arbitrary XYZ."""
    with routes_csv.open() as stream:
        routes = {int(r["reaction_index"]): r for r in csv.DictReader(stream)
                  if start <= int(r["reaction_index"]) < end}
    if set(routes) != set(range(start, end)):
        raise ValueError("route range is incomplete")
    summary = json.loads((pipeline_dir / "summary.json").read_text())
    if summary["energy_method"] != "g-xTB" or not summary["stereo_filter"]["enabled"]:
        raise ValueError("expected the configured stereo-filtered g-xTB pipeline")
    candidates: dict[int, list[dict[str, str]]] = {}
    ranking = pipeline_dir / "candidate_energy_ranking.csv"
    if ranking.exists():
        with ranking.open() as stream:
            for row in csv.DictReader(stream):
                idx = int(row["reaction_index"])
                if idx not in routes or row["rxn_smiles"] != routes[idx]["mapped_reaction_smiles"]:
                    raise ValueError("pipeline route identity/index mismatch")
                if row["selected"] != "1":
                    continue
                if not math.isfinite(float(row["energy_hartree"])):
                    raise ValueError("nonfinite selected energy")
                candidates.setdefault(idx, []).append(row)
    output.mkdir(parents=True, exist_ok=False)
    xyz_dir = output / "xyz"
    xyz_dir.mkdir()
    selected, failures = [], []
    for idx, route in routes.items():
        choices = candidates.get(idx, [])
        if not choices:
            failures.append({"reaction_index": idx, "reaction_id": route["reaction_id"],
                             "pair_id": route["pair_id"],
                             "reason": "No stereo-valid finite-energy retained candidate"})
            continue
        winner = min(choices, key=lambda row: (float(row["energy_hartree"]), int(row["seed"])))
        source = Path(winner["source_xyz"])
        content = source.read_text()
        if content.splitlines()[1] != "rxn_smiles=" + route["mapped_reaction_smiles"]:
            raise ValueError("selected XYZ reaction identity mismatch")
        reactant, _ = _molecules(route["mapped_reaction_smiles"])
        atoms = sorted(reactant.GetAtoms(), key=lambda a: a.GetAtomMapNum())
        if _xyz_elements(content) != [a.GetSymbol() for a in atoms]:
            raise ValueError("selected XYZ mapped element order mismatch")
        if sum(a.GetFormalCharge() for a in atoms) != 0:
            raise ValueError("the selected neutral DPA task contract does not support this charge")
        destination = xyz_dir / f"route-{idx:06d}_ts.xyz"
        shutil.copy2(source, destination)
        selected.append({"reaction_index": idx, "reaction_id": route["reaction_id"],
                         "pair_id": route["pair_id"], "ene_id": route["ene_id"],
                         "diene_id": route["diene_id"], "energy_hartree": winner["energy_hartree"],
                         "seed": int(winner["seed"]), "source_xyz": str(source),
                         "xyz": str(destination.resolve()),
                         "sha256": hashlib.sha256(content.encode()).hexdigest()})
    if selected:
        with (output / "selected-routes.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(selected[0]))
            writer.writeheader()
            writer.writerows(selected)
    result = {"schema": "tricycle.rits-route-handoff/v1", "start": start, "end": end,
              "routes": len(routes), "selected": len(selected), "failed": len(failures),
              "failures": failures, "covered_pairs": len({r["pair_id"] for r in selected}),
              "covered_ene": len({r["ene_id"] for r in selected}),
              "covered_diene": len({r["diene_id"] for r in selected}),
              "selection": "Lowest finite g-xTB energy among native retained cluster minima; seed breaks exact ties",
              "scope": "Selected guess only; neither a proven global minimum nor an optimized TS",
              "pipeline_summary_sha256": hashlib.sha256((pipeline_dir / "summary.json").read_bytes()).hexdigest(),
              "ranking_sha256": hashlib.sha256(ranking.read_bytes()).hexdigest() if ranking.exists() else None,
              "routes_sha256": hashlib.sha256(routes_csv.read_bytes()).hexdigest()}
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(select_route_minima(args.routes, args.pipeline, args.output,
                                         args.start, args.end), indent=2))


if __name__ == "__main__":
    main()
