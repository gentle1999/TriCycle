import csv
import json

import pytest
from tricycle_rits.batch_handoff import select_route_minima


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fixture(tmp_path):
    reaction = "[H:1][H:2]>>[H:1][H:2]"
    route = {"reaction_index": 0, "reaction_id": "r0", "pair_id": "p0",
             "ene_id": "e0", "diene_id": "d0", "mapped_reaction_smiles": reaction}
    routes = tmp_path / "routes.csv"
    write_csv(routes, [route, {**route, "reaction_index": 1, "reaction_id": "r1"}])
    pipeline = tmp_path / "pipeline"
    pipeline.mkdir()
    (pipeline / "summary.json").write_text(json.dumps(
        {"energy_method": "g-xTB", "stereo_filter": {"enabled": True}}))
    rows = []
    for seed, energy in [(0, -1), (2, -2), (1, -2)]:
        xyz = tmp_path / f"seed{seed}.xyz"
        xyz.write_text(f"2\nrxn_smiles={reaction}\nH 0 0 0\nH 1 0 0\n")
        rows.append({"reaction_index": 0, "rxn_smiles": reaction, "selected": 1,
                     "energy_hartree": energy, "seed": seed, "source_xyz": str(xyz)})
    write_csv(pipeline / "candidate_energy_ranking.csv", rows)
    return routes, pipeline, rows


def test_one_minimum_per_route_with_seed_tie_and_missing_route_accounting(tmp_path):
    routes, pipeline, _ = fixture(tmp_path)
    output = tmp_path / "handoff"
    result = select_route_minima(routes, pipeline, output, 0, 2)
    assert (result["selected"], result["failed"]) == (1, 1)
    assert len(list((output / "xyz").glob("*.xyz"))) == 1
    with (output / "selected-routes.csv").open() as stream:
        assert next(csv.DictReader(stream))["seed"] == "1"


def test_nonfinite_energy_and_wrong_identity_fail_closed(tmp_path):
    routes, pipeline, rows = fixture(tmp_path)
    rows[0]["energy_hartree"] = "nan"
    write_csv(pipeline / "candidate_energy_ranking.csv", rows)
    with pytest.raises(ValueError, match="nonfinite"):
        select_route_minima(routes, pipeline, tmp_path / "failed", 0, 2)
    rows[0]["energy_hartree"] = -1
    rows[0]["rxn_smiles"] = "wrong"
    write_csv(pipeline / "candidate_energy_ranking.csv", rows)
    with pytest.raises(ValueError, match="identity"):
        select_route_minima(routes, pipeline, tmp_path / "failed2", 0, 2)
