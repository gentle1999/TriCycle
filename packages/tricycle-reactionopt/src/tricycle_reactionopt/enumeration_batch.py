"""Enumerate an acquisition pair ledger with complete, ordered parallel audits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from .diels_alder import enumerate_diels_alder_reactions, mapped_reaction_csv_fields
from .models import DielsAlderEnumerationRequest, DielsAlderSubstratePair


def _enumerate(row: dict[str, str]) -> dict[str, Any]:
    try:
        pair = DielsAlderSubstratePair(**{key: row[key] for key in
                                        ("ene_id", "diene_id", "ene_smiles", "diene_smiles")})
        result = enumerate_diels_alder_reactions(DielsAlderEnumerationRequest(pairs=(pair,)))
        return {"pair_id": pair.pair_id, "result": result.to_dict(), "error": None}
    except Exception as exc:
        return {"pair_id": row["pair_id"], "result": None,
                "error": f"{type(exc).__name__}: {exc}"}


def enumerate_ledger(pairs_csv: Path, output: Path, workers: int = 8,
                     previous: Path | None = None) -> dict[str, Any]:
    from rdkit import rdBase

    from . import da_stereo, diels_alder, screening_rules

    if workers < 1:
        raise ValueError("workers must be positive")
    with pairs_csv.open() as stream:
        pairs = list(csv.DictReader(stream))
    if not pairs or len({p["pair_id"] for p in pairs}) != len(pairs):
        raise ValueError("pair ledger must be nonempty and unique")
    counts: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    route_ids: set[str] = set()
    prior_routes = []
    if previous is not None:
        prior = json.loads((previous / "manifest.json").read_text())
        if prior["status"] != "succeeded":
            raise ValueError("previous enumeration is incomplete")
        for name, digest in prior["files"].items():
            if hashlib.sha256((previous / name).read_bytes()).hexdigest() != digest:
                raise ValueError("previous enumeration hash mismatch")
        with (previous / "pair-counts.csv").open() as stream:
            counts = list(csv.DictReader(stream))
        if [p["pair_id"] for p in pairs[:len(counts)]] != [p["pair_id"] for p in counts]:
            raise ValueError("previous pairs must be an exact prefix of the expanded ledger")
        with (previous / "routes.csv").open() as stream:
            prior_routes = list(csv.DictReader(stream))
        pair_lookup = {row["pair_id"]: row for row in pairs[:len(counts)]}
        for route in prior_routes:
            pair = pair_lookup[route["pair_id"]]
            if any(route[key] != pair[key] for key in
                   ("ene_id", "diene_id", "ene_smiles", "diene_smiles")):
                raise ValueError("previous route substrate identity differs from the expanded ledger")
        for module in (diels_alder, da_stereo, screening_rules):
            assert module.__file__ is not None
            path = Path(module.__file__)
            if hashlib.sha256(path.read_bytes()).hexdigest() != prior["code_sha256"].get(str(path)):
                raise ValueError("native enumeration implementation differs from the previous run")
        route_ids.update(row["reaction_id"] for row in prior_routes)
        if len(route_ids) != len(prior_routes):
            raise ValueError("previous enumeration contains duplicate routes")
    previous_pairs = len(counts)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "routes.csv").open("x", newline="") as stream, (
        output / "pair-audits.jsonl"
    ).open("x") as audits, (output / "reactions.smi").open("x") as reactions, (
        ProcessPoolExecutor(max_workers=workers)
    ) as pool:
        writer = csv.DictWriter(stream, fieldnames=("reaction_index", *mapped_reaction_csv_fields()))
        writer.writeheader()
        writer.writerows(prior_routes)
        if previous is not None:
            audits.write((previous / "pair-audits.jsonl").read_text())
            reactions.write((previous / "reactions.smi").read_text())
        for index, record in enumerate(pool.map(_enumerate, pairs[previous_pairs:], chunksize=1),
                                       start=previous_pairs):
            audits.write(json.dumps(record) + "\n")
            result = record["result"]
            if result is None or not result["complete"] or not result["candidates"]:
                errors.append({"pair_id": record["pair_id"], "error": record["error"] or
                               "Incomplete or zero-product enumeration"})
                counts.append({"pair_id": record["pair_id"], "routes": 0, "status": "failed"})
                continue
            counts.append({"pair_id": record["pair_id"], "routes": result["candidate_count"],
                           "status": "succeeded"})
            for row in result["candidates"]:
                if row["reaction_id"] in route_ids:
                    raise ValueError("duplicate route identity")
                writer.writerow({"reaction_index": len(route_ids), **row})
                reactions.write(row["mapped_reaction_smiles"] + "\n")
                route_ids.add(row["reaction_id"])
            if (index + 1) % 100 == 0:
                stream.flush()
                audits.flush()
                reactions.flush()
                print(f"Enumerated {index+1}/{len(pairs)} pairs, {len(route_ids)} routes, "
                      f"{len(errors)} failed pairs", flush=True)
    with (output / "pair-counts.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(counts[0]))
        writer.writeheader()
        writer.writerows(counts)
    modules = [Path(__file__), Path(diels_alder.__file__), Path(da_stereo.__file__),
               Path(screening_rules.__file__)]
    manifest = {"schema": "tricycle.acquisition-enumeration/v1",
                "status": "failed" if errors else "succeeded", "pairs": len(pairs),
                "routes": len(route_ids), "errors": errors, "workers": workers,
                "previous_enumeration": str(previous.resolve()) if previous else None,
                "reused_pairs": previous_pairs, "reused_routes": len(prior_routes),
                "stereochemistry": "reactant-constrained", "truncation": None,
                "pair_csv_sha256": hashlib.sha256(pairs_csv.read_bytes()).hexdigest(),
                "rdkit_version": rdBase.rdkitVersion,
                "code_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in modules},
                "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in output.iterdir() if p.is_file()}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if errors:
        raise ValueError(f"{len(errors)} pairs failed; preserve the exception ledger")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    print(json.dumps(enumerate_ledger(args.pairs, args.output, args.workers,
                                     args.previous), indent=2))


if __name__ == "__main__":
    main()
