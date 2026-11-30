"""Coverage-first pair acquisition from an explicitly frozen substrate selection."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def allocate_quotas(ene: list[int], diene: list[int], budget: int,
                    minimum: list[list[int]] | None = None) -> list[list[int]]:
    """Minimize population-proportional L1 error under class/coverage floors."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix, vstack

    n, m = len(ene), len(diene)
    k = n * m
    capacity = np.outer(ene, diene).ravel()
    floors = np.ones(k) if minimum is None else np.maximum(1, np.asarray(minimum).ravel())
    if floors.shape != capacity.shape or (floors > capacity).any():
        raise ValueError("invalid existing class-cell lower bounds")
    if budget > int(capacity.sum()) or budget < max(sum(ene), sum(diene), int(floors.sum())):
        raise ValueError("pair budget cannot satisfy coverage/capacity constraints")
    target = budget * capacity / capacity.sum()
    a = lil_matrix((1 + n + m + 2 * k, 2 * k))
    lower = np.full(a.shape[0], -np.inf)
    upper = np.full(a.shape[0], np.inf)
    a[0, :k] = 1
    lower[0] = upper[0] = budget
    for i, count in enumerate(ene):
        a[1 + i, i * m:(i + 1) * m] = 1
        lower[1 + i] = count
    for j, count in enumerate(diene):
        a[1 + n + j, np.arange(j, k, m)] = 1
        lower[1 + n + j] = count
    for idx in range(k):
        row = 1 + n + m + 2 * idx
        a[row, idx], a[row, k + idx] = 1, -1
        a[row + 1, idx], a[row + 1, k + idx] = -1, -1
        upper[row], upper[row + 1] = target[idx], -target[idx]
    bounds = Bounds(np.r_[floors, np.zeros(k)], np.r_[capacity, np.full(k, np.inf)])
    integral = np.r_[np.ones(k), np.zeros(k)]
    cost = np.r_[np.zeros(k), np.ones(k)]
    result = milp(cost, integrality=integral, bounds=bounds,
                  constraints=LinearConstraint(a.tocsr(), lower, upper),
                  options={"mip_rel_gap": 0.0})
    if not result.success:
        raise ValueError(f"class quota optimization failed: {result.message}")
    # Resolve equivalent L1 allocations with ascending class-cell rank; stable
    # variable ordering also makes remaining solver ties reproducible.
    a2 = vstack([a.tocsr(), cost.reshape(1, -1)]).tocsr()
    result2 = milp(np.r_[np.arange(1, k + 1) / k, np.zeros(k)],
                   integrality=integral, bounds=bounds,
                   constraints=LinearConstraint(a2, np.r_[lower, -np.inf],
                                                np.r_[upper, result.fun + 1e-7]),
                   options={"mip_rel_gap": 0.0})
    if not result2.success:
        raise ValueError(f"class quota tie resolution failed: {result2.message}")
    q = np.rint(result2.x[:k]).astype(int).reshape(n, m)
    if (q.sum() != budget or (q.sum(axis=1) < ene).any()
            or (q.sum(axis=0) < diene).any() or (q.ravel() < floors).any()
            or (q.ravel() > capacity).any()):
        raise ValueError("invalid integer class quotas")
    return q.tolist()


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _selection_fingerprint(selection_dir: Path, metadata: dict[str, Any],
                           freeze_sha256: str) -> dict[str, Any]:
    """Verify either a frozen MaxMin table or its success-preserving promotion."""
    if metadata.get("schema_version") == "tricycle.embedding-replacement/v1":
        if _digest(selection_dir / "selection.json") != freeze_sha256:
            raise ValueError("selection manifest hash mismatch")
        source = Path(metadata["source_selection_dir"])
        source_manifest = source / "selection.json"
        if _digest(source_manifest) != metadata["source_selection_manifest_sha256"]:
            raise ValueError("embedding replacement source selection changed")
        original = json.loads(source_manifest.read_text())
        fingerprint = _selection_fingerprint(source, original, _digest(source_manifest))
        if (_digest(Path(metadata["failed_sampling_json"])) != metadata["failed_sampling_sha256"]
                or int(metadata["replacement_conformers"]) < 1):
            raise ValueError("embedding replacement failure or conformer evidence changed")
        if metadata["status"] != "succeeded" or metadata["selected_counts"] != {
                "ene": 1000, "diene": 1000}:
            raise ValueError("embedding replacement was not successfully validated")
        if (metadata["class_minimum_distance_after"] + 1e-12 <
                metadata["class_minimum_distance_before"]):
            raise ValueError("embedding replacement reduced class diversity")
        for role in ("ene", "diene"):
            if _digest(source / f"selected-{role}.csv") != original["roles"][role]["selected_sha256"]:
                raise ValueError("embedding replacement source selected table changed")
            if _digest(selection_dir / f"selected-{role}.csv") != metadata["outputs"][role]:
                raise ValueError("embedding replacement selected table changed")
        role = metadata["role"]
        if role not in {"ene", "diene"}:
            raise ValueError("embedding replacement role is invalid")
        with (source / f"selected-{role}.csv").open(newline="") as stream:
            old_rows = list(csv.DictReader(stream))
        with (selection_dir / f"selected-{role}.csv").open(newline="") as stream:
            new_rows = list(csv.DictReader(stream))
        changes = [(old, new) for old, new in zip(old_rows, new_rows, strict=True)
                   if old["isomeric_smiles"] != new["isomeric_smiles"]]
        if (len(changes) != 1 or changes[0][0]["zinc_id"] != metadata["failed_zinc_id"]
                or changes[0][1]["zinc_id"] != metadata["replacement_zinc_id"]
                or changes[0][0]["class_id"] != changes[0][1]["class_id"]
                or changes[0][0]["class_id"] != metadata["class_id"]):
            raise ValueError("embedding replacement changed more than one class-local identity")
        unchanged = "diene" if role == "ene" else "ene"
        if _digest(selection_dir / f"selected-{unchanged}.csv") != _digest(source / f"selected-{unchanged}.csv"):
            raise ValueError("embedding replacement changed the other role")
        return fingerprint
    if "freeze_sha256" in metadata:
        actual = hashlib.sha256(json.dumps(metadata["outputs"], sort_keys=True).encode()).hexdigest()
        if actual != freeze_sha256 or metadata["freeze_sha256"] != freeze_sha256:
            raise ValueError("selection freeze hash mismatch")
        if metadata["status"] != "succeeded" or not metadata["selected_revalidated"]:
            raise ValueError("selection was not successfully validated")
        return metadata["fingerprint"]
    if metadata.get("schema_version") != "success-preserving-selection-v1":
        raise ValueError("unsupported selected-substrate manifest")
    if _digest(selection_dir / "selection.json") != freeze_sha256:
        raise ValueError("selection manifest hash mismatch")
    baseline = Path(metadata["request"]["baseline_dir"]) / "selection.json"
    if _digest(baseline) != metadata["baseline_sha256"]:
        raise ValueError("promoted selection baseline hash mismatch")
    baseline_record = json.loads(baseline.read_text())
    if (metadata["status"] != "succeeded" or baseline_record["status"] != "succeeded"
            or not baseline_record["selected_revalidated"]
            or not all(metadata["roles"][role]["minimum_distance_preserved"]
                       for role in ("ene", "diene"))):
        raise ValueError("promoted selection was not successfully validated")
    return baseline_record["fingerprint"]


def _canonical_unmapped(smiles: str) -> str:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("historical mapped reaction could not be parsed")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)


def _history_overlap(source: Path, tables: list[list[dict[str, str]]]
                     ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Index accepted prior DPA paths by stereo-aware substrate and product identity."""
    manifest_path = source.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete" or manifest.get("data") != source.name:
        raise ValueError("historical DPA source is not the complete accepted package")
    lookups = [{row["isomeric_smiles"]: idx for idx, row in enumerate(table)}
               for table in tables]
    if any(len(lookup) != len(table) for lookup, table in zip(lookups, tables, strict=True)):
        raise ValueError("selected substrate identities are not unique")
    counts: Counter[tuple[int, int]] = Counter()
    routes: list[dict[str, Any]] = []
    route_keys: set[tuple[int, int, str]] = set()
    total = 0
    with gzip.open(source, "rt", newline="") as stream:
        for source_row, row in enumerate(csv.DictReader(stream)):
            total += 1
            reactants, product = row["mapped_reaction_smiles"].split(">>")
            parts = reactants.split(".")
            if len(parts) != 2:
                continue
            first, second = map(_canonical_unmapped, parts)
            if first in lookups[0] and second in lookups[1]:
                ene, diene = lookups[0][first], lookups[1][second]
            elif second in lookups[0] and first in lookups[1]:
                ene, diene = lookups[0][second], lookups[1][first]
            else:
                continue
            product_smiles = _canonical_unmapped(product)
            key = ene, diene, product_smiles
            if key in route_keys:
                raise ValueError("historical DPA package has duplicate canonical routes")
            route_keys.add(key)
            counts[ene, diene] += 1
            routes.append({"ene_index": ene, "diene_index": diene,
                           "product_smiles": product_smiles, "source_row": source_row,
                           "mapped_reaction_sha256": hashlib.sha256(
                               row["mapped_reaction_smiles"].encode()).hexdigest()})
    if total != manifest["total_unique_successes"]:
        raise ValueError("historical DPA package count differs from manifest")
    pairs = [{"ene_index": ene, "diene_index": diene, "accepted_routes": count}
             for (ene, diene), count in sorted(counts.items())]
    summary = {"source": str(source.resolve()), "source_sha256": _digest(source),
               "source_manifest_sha256": _digest(manifest_path),
               "source_accepted_routes": total, "selected_accepted_routes": len(routes),
               "selected_historical_pairs": len(pairs)}
    return pairs, routes, summary


def _carry_over_pairs(source: Path, tables: list[list[dict[str, str]]],
                      fingerprint: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reindex intact prior pairs by exact stereochemical substrate identity."""
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "succeeded" or manifest.get("schema") != "tricycle.initial-pairs/v1":
        raise ValueError("carry-over pair selection is incomplete or unsupported")
    selection = Path(manifest["selection_dir"])
    prior_selection = json.loads((selection / "selection.json").read_text())
    if _selection_fingerprint(selection, prior_selection, manifest["freeze_sha256"]) != fingerprint:
        raise ValueError("carry-over fingerprint protocol differs")
    for role in ("ene", "diene"):
        if _digest(selection / f"selected-{role}.csv") != manifest["selected_table_sha256"][role]:
            raise ValueError("carry-over selected substrate table changed")
    pair_path = source / "pairs.csv"
    if _digest(pair_path) != manifest["files"]["pairs.csv"]:
        raise ValueError("carry-over pair ledger changed")
    lookups = [{row["isomeric_smiles"]: (index, row) for index, row in enumerate(table)}
               for table in tables]
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    total = 0
    with pair_path.open(newline="") as stream:
        for prior in csv.DictReader(stream):
            total += 1
            pair_id = prior["pair_id"]
            if pair_id in seen or pair_id != prior["ene_id"] + "+" + prior["diene_id"]:
                raise ValueError("carry-over pair identity is invalid or duplicated")
            seen.add(pair_id)
            for role in ("ene", "diene"):
                identity = role + "-" + hashlib.sha256(prior[f"{role}_smiles"].encode()).hexdigest()[:20]
                if prior[f"{role}_id"] != identity:
                    raise ValueError("carry-over substrate identity differs from its structure")
            ene = lookups[0].get(prior["ene_smiles"])
            diene = lookups[1].get(prior["diene_smiles"])
            if ene is None or diene is None:
                continue
            e, er = ene
            d, dr = diene
            rows.append({"pair_id": pair_id, "ene_id": er["identity_id"],
                         "diene_id": dr["identity_id"], "ene_index": e, "diene_index": d,
                         "ene_smiles": er["isomeric_smiles"],
                         "diene_smiles": dr["isomeric_smiles"],
                         "ene_class": er["class_id"], "diene_class": dr["class_id"],
                         "minimum_pair_distance": "", "selection_reason": "carried_prior_pair"})
    if total != manifest["selected_pairs"]:
        raise ValueError("carry-over pair count differs from its manifest")
    return rows, {"source": str(source.resolve()),
                  "source_manifest_sha256": _digest(manifest_path),
                  "source_pairs_sha256": _digest(pair_path),
                  "source_pairs": total, "retained_pairs": len(rows),
                  "excluded_pairs": total - len(rows)}


def select_pairs(selection_dir: Path, freeze_sha256: str, output: Path,
                 budget: int = 9000, reserve: int = 1000,
                 seed: int = 42, shortlist: int = 16,
                 previous: Path | None = None,
                 historical_accepted_csv: Path | None = None,
                 carry_over: Path | None = None) -> dict[str, Any]:
    """Choose distinct pairs; report planned coverage independently of TS success."""
    import numpy as np
    import scipy
    from rdkit import DataStructs, rdBase

    if budget < 1 or reserve < 0 or shortlist < 1:
        raise ValueError("invalid acquisition settings")
    freeze = selection_dir / "selection.json"
    metadata = json.loads(freeze.read_text())
    fingerprint = _selection_fingerprint(selection_dir, metadata, freeze_sha256)
    if previous is not None and (historical_accepted_csv is not None or carry_over is not None):
        raise ValueError("history and cross-space carry-over may only seed an initial selection")
    tables, classes, groups, similarities = [], [], [], []
    hashes = {}
    for role in ("ene", "diene"):
        path = selection_dir / f"selected-{role}.csv"
        hashes[role] = _digest(path)
        if metadata.get("schema_version") == "tricycle.embedding-replacement/v1":
            expected_hash = metadata["outputs"][role]
            expected_count = metadata["selected_counts"][role]
        else:
            expected_hash = metadata["roles"][role]["selected_sha256"]
            expected_count = metadata["roles"][role]["selected"]
        if hashes[role] != expected_hash:
            raise ValueError(f"{role} table hash mismatch")
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        if (len(rows) != expected_count
                or len({r["isomeric_smiles"] for r in rows}) != len(rows)):
            raise ValueError(f"{role} identity/count mismatch")
        fps, group = [], defaultdict(list)
        for idx, row in enumerate(rows):
            row["identity_id"] = role + "-" + hashlib.sha256(
                row["isomeric_smiles"].encode()).hexdigest()[:20]
            group[row["class_id"]].append(idx)
            fp = DataStructs.ExplicitBitVect(fingerprint["bits"])
            fp.SetBitsFromList(json.loads(row["ecfp6_on_bits"]))
            fps.append(fp)
        tables.append(rows)
        classes.append(sorted(group))
        groups.append(group)
        similarities.append(np.asarray([DataStructs.BulkTanimotoSimilarity(fp, fps)
                                        for fp in fps], dtype=np.float64))
    previous_rows = []
    previous_counts: Counter = Counter()
    history_pairs: list[dict[str, Any]] = []
    history_routes: list[dict[str, Any]] = []
    history_summary: dict[str, Any] | None = None
    carry_over_summary: dict[str, Any] | None = None
    if historical_accepted_csv is not None:
        history_pairs, history_routes, history_summary = _history_overlap(
            historical_accepted_csv, tables)
        if len(history_pairs) > budget:
            raise ValueError("historical pairs exceed the initial pair budget")
        for pair in history_pairs:
            e, d = pair["ene_index"], pair["diene_index"]
            er, dr = tables[0][e], tables[1][d]
            previous_rows.append({"pair_id": er["identity_id"] + "+" + dr["identity_id"],
                                  "ene_id": er["identity_id"], "diene_id": dr["identity_id"],
                                  "ene_index": e, "diene_index": d,
                                  "ene_smiles": er["isomeric_smiles"],
                                  "diene_smiles": dr["isomeric_smiles"],
                                  "ene_class": er["class_id"], "diene_class": dr["class_id"],
                                  "minimum_pair_distance": "",
                                  "selection_reason": "accepted_historical_route"})
        previous_counts.update((r["ene_class"], r["diene_class"])
                               for r in previous_rows)
    if previous is not None:
        prior = json.loads((previous / "manifest.json").read_text())
        if (prior["status"] != "succeeded" or prior["freeze_sha256"] != freeze_sha256
                or prior["selected_table_sha256"] != hashes
                or _digest(previous / "pairs.csv") != prior["files"]["pairs.csv"]):
            raise ValueError("previous selection binding mismatch")
        with (previous / "pairs.csv").open() as stream:
            previous_rows = list(csv.DictReader(stream))
        for row in previous_rows:
            row.setdefault("selection_reason", "preserved_prior_selection")
        previous_counts.update((row["ene_class"], row["diene_class"]) for row in previous_rows)
    if carry_over is not None:
        carried, carry_over_summary = _carry_over_pairs(carry_over, tables, fingerprint)
        already = {row["pair_id"] for row in previous_rows}
        for row in carried:
            if row["pair_id"] not in already:
                previous_rows.append(row)
                previous_counts[row["ene_class"], row["diene_class"]] += 1
                already.add(row["pair_id"])
        carry_over_summary["newly_seeded_pairs"] = len(already) - len(history_pairs)
    quotas = allocate_quotas([len(groups[0][c]) for c in classes[0]],
                            [len(groups[1][c]) for c in classes[1]], budget,
                            [[previous_counts[ec, dc] for dc in classes[1]] for ec in classes[0]])
    # Quotas are fixed before molecular choices. Complete cell candidate lists
    # are ranked by degree/partner-class exposure; MaxMin uses a deterministic
    # shortlist only within equally preferred degree/exposure candidates.
    output.mkdir(parents=True, exist_ok=False)
    if history_summary is not None:
        _write_csv(output / "historical-pairs.csv", history_pairs)
        _write_csv(output / "historical-routes.csv", history_routes)
        (output / "historical-source.json").write_text(
            json.dumps(history_summary, indent=2) + "\n")
    degrees = [np.zeros(len(t), dtype=int) for t in tables]
    exposure: list[Counter] = [Counter(), Counter()]
    used: set[tuple[int, int]] = set()
    chosen: list[tuple[int, int]] = []
    decisions, quota_rows = [], []
    for row in previous_rows:
        e, d = int(row["ene_index"]), int(row["diene_index"])
        if (row["ene_id"] != tables[0][e]["identity_id"]
                or row["diene_id"] != tables[1][d]["identity_id"] or (e, d) in used):
            raise ValueError("invalid previous pair identity")
        used.add((e, d))
        chosen.append((e, d))
        decisions.append(row)
        degrees[0][e] += 1
        degrees[1][d] += 1
        exposure[0][(e, row["diene_class"])] += 1
        exposure[1][(d, row["ene_class"])] += 1
    for ai, ec in enumerate(classes[0]):
        for bi, dc in enumerate(classes[1]):
            quota = quotas[ai][bi]
            quota_rows.append({"ene_class": ec, "diene_class": dc, "quota": quota})
            ee_grid, dd_grid = np.meshgrid(groups[0][ec], groups[1][dc], indexing="ij")
            ee, dd = ee_grid.ravel(), dd_grid.ravel()
            order = np.asarray([int.from_bytes(hashlib.sha256(
                f"{seed}:{tables[0][e]['identity_id']}:{tables[1][d]['identity_id']}".encode()
            ).digest()[:8], "big") for e, d in zip(ee, dd, strict=True)], dtype=np.uint64)
            available = np.asarray([(int(e), int(d)) not in used
                                    for e, d in zip(ee, dd, strict=True)])
            for _ in range(quota - previous_counts[ec, dc]):
                eligible = np.flatnonzero(available)
                # Maximize newly covered identities before degree balance.
                new = (degrees[0][ee[eligible]] == 0).astype(int) + (
                    degrees[1][dd[eligible]] == 0).astype(int)
                eligible = eligible[new == new.max()]
                total = degrees[0][ee[eligible]] + degrees[1][dd[eligible]]
                eligible = eligible[total == total.min()]
                exp = np.asarray([exposure[0][(int(ee[i]), dc)] +
                                  exposure[1][(int(dd[i]), ec)] for i in eligible])
                eligible = eligible[exp == exp.min()]
                eligible = eligible[np.argsort(order[eligible], kind="stable")[:shortlist]]
                if chosen:
                    se, sd = np.asarray(chosen).T
                    scores = 1 - np.max((similarities[0][ee[eligible, None], se] +
                                         similarities[1][dd[eligible, None], sd]) / 2, axis=1)
                    top = eligible[scores == scores.max()]
                    pick = min(top, key=lambda i: (tables[0][ee[i]]["identity_id"],
                                                  tables[1][dd[i]]["identity_id"]))
                    distance = float(scores.max())
                else:
                    pick, distance = eligible[0], 1.0
                e, d = int(ee[pick]), int(dd[pick])
                available[pick] = False
                if (e, d) in used:
                    raise ValueError("duplicate pair")
                used.add((e, d))
                chosen.append((e, d))
                degrees[0][e] += 1
                degrees[1][d] += 1
                exposure[0][(e, dc)] += 1
                exposure[1][(d, ec)] += 1
                er, dr = tables[0][e], tables[1][d]
                decisions.append({"pair_id": er["identity_id"] + "+" + dr["identity_id"],
                                  "ene_id": er["identity_id"], "diene_id": dr["identity_id"],
                                  "ene_index": e, "diene_index": d,
                                  "ene_smiles": er["isomeric_smiles"],
                                  "diene_smiles": dr["isomeric_smiles"],
                                  "ene_class": ec, "diene_class": dc,
                                  "minimum_pair_distance": distance,
                                  "selection_reason": "coverage_diversity_design"})
            if len(decisions) % 100 < quota:
                print(f"Selected {len(decisions)}/{budget} pairs", flush=True)
    coverage = []
    for role_idx, role in enumerate(("ene", "diene")):
        for idx, row in enumerate(tables[role_idx]):
            partners = [d if role_idx == 0 else e for e, d in chosen
                        if (e if role_idx == 0 else d) == idx]
            partner_sim = similarities[1-role_idx]
            distances = [1-float(partner_sim[a, b]) for x, a in enumerate(partners)
                         for b in partners[x+1:]]
            coverage.append({"role": role, "identity_id": row["identity_id"],
                             "class_id": row["class_id"], "degree": int(degrees[role_idx][idx]),
                             "minimum_partner_distance": min(distances) if distances else ""})
    _write_csv(output / "pairs.csv", decisions)
    _write_csv(output / "class-quotas.csv", quota_rows)
    _write_csv(output / "substrate-coverage.csv", coverage)
    missing = [r["identity_id"] for r in coverage if r["degree"] == 0]
    manifest = {"schema": "tricycle.initial-pairs/v1", "status": "failed" if missing else "succeeded",
                "selection_dir": str(selection_dir.resolve()), "freeze_sha256": freeze_sha256,
                "selected_table_sha256": hashes, "selected_pairs": len(chosen), "reserve_pairs": reserve,
                "maximum_total_pairs": budget + reserve, "missing_substrates": missing,
                "previous_selection": str(previous.resolve()) if previous else None,
                "preserved_previous_pairs": len(previous_rows) if previous else 0,
                "carry_over": carry_over_summary,
                "historical_reuse": history_summary,
                "covered_ene": int((degrees[0] > 0).sum()), "covered_diene": int((degrees[1] > 0).sum()),
                "occupied_class_cells": len(quota_rows), "seed": seed, "shortlist": shortlist,
                "quota_method": "Integer minimum L1 deviation from Cartesian population weights; ascending class-cell rank secondary objective",
                "pair_method": "New identity coverage, total degree, partner-class exposure; SHA256 shortlist then role-preserving ECFP6 MaxMin; canonical ID ties",
                "approximation": "MaxMin over a deterministic shortlist of equally preferred candidates, not exhaustive global pair MaxMin",
                "scipy_version": scipy.__version__, "rdkit_version": rdBase.rdkitVersion,
                "code_sha256": _digest(Path(__file__)),
                "files": {p.name: _digest(p) for p in output.glob("*.csv")}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if missing:
        raise ValueError(f"molecule-level coverage failed for {len(missing)} identities")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-dir", type=Path, required=True)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=9000)
    parser.add_argument("--reserve", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shortlist", type=int, default=16)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--historical-accepted-csv", type=Path)
    parser.add_argument("--carry-over", type=Path)
    args = parser.parse_args()
    print(json.dumps(select_pairs(args.selection_dir, args.freeze_sha256, args.output,
                                  args.budget, args.reserve, args.seed, args.shortlist,
                                  args.previous, args.historical_accepted_csv,
                                  args.carry_over), indent=2))


if __name__ == "__main__":
    main()
