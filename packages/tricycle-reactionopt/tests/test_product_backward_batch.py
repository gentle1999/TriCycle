from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
from tricycle_reactionopt import product_backward_batch as batch_module
from tricycle_reactionopt.product_backward import ProductBackwardConfig
from tricycle_reactionopt.product_backward_batch import (
    BatchRequest,
    choose_minimum,
    parse_energy,
    recover,
    run,
    verify_handoff,
)


def test_ranking_uses_finite_ts_energy_and_stable_ties():
    candidates = [
        dict(candidate_index=0, success=False, energy_hartree=-1000.0),
        dict(candidate_index=1, success=True, energy_hartree=float("nan")),
        dict(candidate_index=3, success=True, energy_hartree=-10.0),
        dict(candidate_index=2, success=True, energy_hartree=-10.0),
    ]
    assert choose_minimum(candidates)["candidate_index"] == 2
    with pytest.raises(ValueError, match="No finite"):
        choose_minimum(candidates[:2])
    assert parse_energy("TOTAL ENERGY -1.0 Eh\nTOTAL ENERGY -2.0E+1 Eh") == -20
    assert parse_energy("TOTAL ENERGY 1e999 Eh") is None


def test_request_rejects_nested_parallelism_and_unknown_fields():
    kwargs = dict(routes_csv="absent.csv", output_dir="out", gxtb_binary="xtb",
                  gxtb_sha256="a" * 64)
    with pytest.raises(ValueError, match="num_threads=1"):
        BatchRequest(**kwargs, product_backward=ProductBackwardConfig(num_threads=4))
    with pytest.raises(ValueError, match="Unknown"):
        BatchRequest.from_mapping({**kwargs, "fallback": "uff"})
    with pytest.raises(ValueError, match="finite"):
        BatchRequest(**kwargs, energy_timeout=float("nan"))


def test_route_waits_for_child_exit_before_close_after_early_join(tmp_path, monkeypatch):
    route = {'reaction_index': '0', 'reaction_id': 'r0', 'pair_id': 'p0',
             'ene_id': 'e0', 'diene_id': 'd0', 'mapped_reaction_smiles': 'C=C.C=CC=C>>C1CC=CCC1'}
    request = BatchRequest('routes.csv', str(tmp_path / 'output'), 'xtb', 'a' * 64)
    joins = []

    class EarlyJoinProcess:
        pid = 123456789
        exitcode = None

        def __init__(self, target, args):
            self.args = args

        def start(self):
            _, payload, attempt_name = self.args
            folder = Path(payload['output_dir']) / 'routes/000000' / attempt_name
            (folder / 'outcome.json').write_text(json.dumps({**route, 'status': 'succeeded',
                                                              'attempt': attempt_name}))

        def join(self, timeout=None):
            joins.append(timeout)
            if len(joins) == 2:
                self.exitcode = 0

        def close(self):
            assert self.exitcode == 0, 'Child was closed before it exited'

    class Context:
        Process = EarlyJoinProcess

    monkeypatch.setattr(batch_module.multiprocessing, 'get_context', lambda _: Context())
    monkeypatch.setattr(batch_module.os, 'killpg', lambda *_: None)
    result = batch_module._run_route(route, batch_module.asdict(request))
    assert result['status'] == 'succeeded'
    assert len(joins) == 2


def test_spawned_batch_failure_ledger_and_verified_resume(tmp_path: Path):
    # Real geometry construction and independent processes; a fake external
    # executable supplies deterministic energies for this integration test only.
    import tomllib

    root = Path(__file__).resolve().parents[3]
    example = tomllib.loads((root / "configs/example-reactionopt-product-backward-request.toml").read_text())
    routes = tmp_path / "routes.csv"
    with routes.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["reaction_index", "reaction_id", "pair_id",
                                                   "ene_id", "diene_id", "mapped_reaction_smiles"])
        writer.writeheader()
        for index, smiles in enumerate([example["reaction_smiles"], "invalid"]):
            writer.writerow(dict(reaction_index=index, reaction_id=f"r{index}", pair_id=f"p{index}",
                                 ene_id=f"e{index}", diene_id=f"d{index}", mapped_reaction_smiles=smiles))
    binary = tmp_path / "xtb"
    binary.write_text('#!/bin/sh\nif [ "$1" = "--help" ]; then echo --gxtb; '
                      'else echo "TOTAL ENERGY -12.5 Eh"; fi\n')
    binary.chmod(0o755)
    request = BatchRequest(str(routes), str(tmp_path / "output"), str(binary),
                           hashlib.sha256(binary.read_bytes()).hexdigest(), workers=2,
                           product_backward=ProductBackwardConfig(force_field="uff", target_confs=2,
                                                                   num_threads=1))
    first = run(request, limit=1)
    assert first["status"] == "partial" and first["completed"] == 1
    assert first["selected"] == 1
    output = Path(request.output_dir)
    with pytest.raises(ValueError, match="completed"):
        verify_handoff(output)
    assert len(verify_handoff(output, allow_partial=True)) == 1
    original = (output / "routes/000000/result.json").read_bytes()
    success = json.loads(original)
    assert success["worker_pid"] != os.getpid()
    assert success["energy_hartree"] == -12.5
    assert isinstance(json.loads((output / "routes/000000/attempt-000/embedding.json").read_text()), list)
    assert "attempt-000/embedding.json" in success["files"]
    second = run(request)
    assert second["status"] == "completed_with_failures"
    assert second["selected"] == second["failed"] == 1
    assert second["missing_ene"] == ["e1"]
    assert len(verify_handoff(output)) == 1
    assert (output / "routes/000000/result.json").read_bytes() == original
    assert len(list((output / "xyz").glob("*.xyz"))) == 1
    assert "reaction_smiles must use" in (output / "routes/000001/attempt-000/failure.log").read_text()
    with pytest.raises(ValueError, match="changed"):
        run(replace(request, energy_timeout=301.0))
    recovered_request = replace(request, output_dir=str(tmp_path / "recovered"), max_retries=3)
    with pytest.raises(ValueError, match="scientific bindings"):
        recover(replace(recovered_request, energy_timeout=301.0), output)
    source_manifest = (output / "manifest.json").read_bytes()
    receipt = recover(recovered_request, output)
    assert receipt["reused_successes"] == 1
    recovered = run(recovered_request)
    assert recovered["selected"] == recovered["failed"] == 1
    assert (output / "manifest.json").read_bytes() == source_manifest
    assert (tmp_path / "recovered/routes/000000/result.json").read_bytes() == original
    assert json.loads((tmp_path / "recovered/routes/000001/result.json").read_text())["attempt_count"] == 4
    assert len(verify_handoff(tmp_path / "recovered")) == 1
    scaled_request = replace(recovered_request, output_dir=str(tmp_path / "scaled"), workers=3)
    with pytest.raises(ValueError, match="scientific bindings"):
        recover(scaled_request, tmp_path / "recovered")
    recover(scaled_request, tmp_path / "recovered", allow_worker_change=True)
    failed_bytes = (tmp_path / "recovered/routes/000001/result.json").read_bytes()
    scaled = run(scaled_request)
    assert scaled["workers"] == 3 and scaled["completed"] == 2
    assert (tmp_path / "scaled/routes/000001/result.json").read_bytes() == failed_bytes
    assert (tmp_path / "scaled/routes/000000/result.json").read_bytes() == original
    source_rows = list(csv.DictReader(routes.open()))
    subset_csv = tmp_path / "subset.csv"

    def write_subset(rows):
        with subset_csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=source_rows[0].keys())
            writer.writeheader()
            for index, row in enumerate(rows):
                writer.writerow({**row, "reaction_index": index})

    # Reindex both identities to exercise XYZ relocation and immutable attempt
    # evidence; then exclude the failed identity from this reordered source.
    write_subset(list(reversed(source_rows)))
    reordered_request = replace(scaled_request, routes_csv=str(subset_csv),
                                output_dir=str(tmp_path / "reordered"))
    with pytest.raises(ValueError, match="scientific bindings"):
        recover(reordered_request, tmp_path / "scaled")
    with pytest.raises(ValueError, match="scientific bindings"):
        recover(replace(reordered_request, energy_timeout=301), tmp_path / "scaled",
                allow_route_subset=True)
    write_subset([{**source_rows[0], "mapped_reaction_smiles": "changed"}])
    with pytest.raises(ValueError, match="unchanged source route identities"):
        recover(reordered_request, tmp_path / "scaled", allow_route_subset=True)
    write_subset(list(reversed(source_rows)))
    receipt = recover(reordered_request, tmp_path / "scaled", allow_route_subset=True)
    assert receipt["reused_successes"] == 1
    reordered = run(reordered_request)
    assert reordered["selected"] == reordered["failed"] == 1
    assert len(verify_handoff(tmp_path / "reordered")) == 1
    remapped = json.loads((tmp_path / "reordered/routes/000001/result.json").read_text())
    assert remapped["reaction_index"] == 1 and remapped["xyz"] == "xyz/route-000001_ts.xyz"
    assert remapped["files"] == success["files"]
    final_csv = tmp_path / "only-success.csv"
    with final_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=source_rows[0].keys())
        writer.writeheader()
        writer.writerow(source_rows[0])
    subset_request = replace(reordered_request, routes_csv=str(final_csv),
                             output_dir=str(tmp_path / "only-success"))
    receipt = recover(subset_request, tmp_path / "reordered", allow_route_subset=True)
    assert receipt["excluded_routes"] == 1 and receipt["reused_successes"] == 1
    assert run(subset_request)["status"] == "succeeded"
    assert len(verify_handoff(tmp_path / "only-success")) == 1
    assert not (tmp_path / "only-success/routes/000001").exists()
    assert (tmp_path / "scaled/routes/000000/result.json").read_bytes() == original
    # A new design may mix unchanged source routes with entirely new identities.
    # Successful evidence is copied exactly; new rows remain pending.
    write_subset([{**source_rows[1], 'reaction_id': 'brand-new'}, source_rows[0]])
    mixed_request = replace(subset_request, routes_csv=str(subset_csv),
                            output_dir=str(tmp_path / 'mixed'),
                            product_backward=replace(subset_request.product_backward,
                                precursor_cache_dir=str(tmp_path / 'new-cache')))
    with pytest.raises(ValueError, match='scientific bindings'):
        recover(replace(mixed_request, energy_timeout=301), tmp_path / 'only-success',
                allow_route_reselection=True)
    receipt = recover(mixed_request, tmp_path / 'only-success', allow_route_reselection=True)
    assert receipt['reused_successes'] == receipt['new_routes'] == 1
    assert receipt['excluded_routes'] == 0
    assert not (tmp_path / 'mixed/routes/000000').exists()
    retained = json.loads((tmp_path / 'mixed/routes/000001/result.json').read_text())
    assert retained['xyz'] == 'xyz/route-000001_ts.xyz' and retained['files'] == success['files']
    mixed = run(mixed_request)
    assert mixed['selected'] == mixed['failed'] == 1
    assert len(verify_handoff(tmp_path / 'mixed')) == 1
    (output / success["xyz"]).write_text("tampered")
    with pytest.raises(ValueError, match="XYZ changed"):
        run(request)


def test_worker_preserves_embedding_evidence_when_geometry_fails(tmp_path, monkeypatch):
    from dataclasses import asdict

    from rdkit import Chem
    from tricycle_reactionopt.product_backward_batch import _worker
    from tricycle_reactionopt.product_geometry import embedding, pipeline

    def rejected(*args, **kwargs):
        raise ValueError("synthetic embedding rejection")

    def fail_geometry(*args, **kwargs):
        embedding.fallback_embed(Chem.AddHs(Chem.MolFromSmiles("CC")), target_confs=1)
        raise ValueError("No accepted geometry")

    import tomllib
    root = Path(__file__).resolve().parents[3]
    example = tomllib.loads((root / "configs/example-reactionopt-product-backward-request.toml").read_text())
    request = BatchRequest("unused", str(tmp_path), "unused", "a" * 64)
    attempt = tmp_path / "routes/000000/attempt-000"
    attempt.mkdir(parents=True)
    monkeypatch.setattr(embedding, "EmbedMultipleConfs", rejected)
    monkeypatch.setattr(pipeline, "generate_paths", fail_geometry)
    result = _worker({"reaction_index": "0", "mapped_reaction_smiles": example["reaction_smiles"]},
                     asdict(request), "attempt-000")
    assert result["status"] == "failed"
    records = json.loads((attempt / "embedding.json").read_text())
    assert len(records) == 1
    assert all("synthetic embedding rejection" in a["error"] for a in records[0]["attempts"])
    assert "attempt-000/embedding.json" in result["files"]


def _fault_child(route, payload, attempt_name):
    """Actual process death; no monkeypatched executor or simulated Future."""
    import signal
    import time

    os.setsid()
    folder = Path(payload['output_dir']) / 'routes' / f"{int(route['reaction_index']):06d}"
    attempt = folder / attempt_name
    (attempt / 'started').write_text(str(os.getpid()))
    if route['reaction_index'] == '0' and attempt_name == 'attempt-000':
        os.kill(os.getpid(), signal.SIGKILL)
    if route['reaction_index'] == '2':
        os._exit(17)
    if route['reaction_index'] == '1':
        time.sleep(1.5)
    (attempt / 'outcome.json').write_text(json.dumps({**route, 'status': 'succeeded',
                                                    'attempt': attempt_name, 'worker_pid': os.getpid()}))


def test_native_crash_retries_only_its_route_and_exhaustion_is_terminal(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import asdict

    from tricycle_reactionopt.product_backward_batch import _run_route

    request = BatchRequest('unused', str(tmp_path), 'unused', 'a' * 64, workers=2, max_retries=2)
    routes = [dict(reaction_index=str(i), reaction_id=f'r{i}') for i in range(4)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_run_route, r, asdict(request), target=_fault_child) for r in routes]
        records = [f.result(timeout=30) for f in futures]
    assert [r['status'] for r in records] == ['succeeded', 'succeeded', 'failed', 'succeeded']
    assert [r['attempt_count'] for r in records] == [2, 1, 3, 1]
    crash = json.loads((tmp_path / 'routes/000000/attempt-000/process-exit.json').read_text())
    assert crash['signal'] == 'SIGKILL' and crash['exitcode'] == -9
    assert records[0]['worker_pid'] != crash['pid']
    for attempt in (tmp_path / 'routes/000002').glob('attempt-*'):
        assert json.loads((attempt / 'process-exit.json').read_text())['exitcode'] == 17
    # An interrupted coordinator must not reset an exhausted retry budget.
    again = _run_route(routes[2], asdict(request), target=_fault_child)
    assert again['attempt_count'] == 3 and again['status'] == 'failed'
