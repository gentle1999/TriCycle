from __future__ import annotations

import csv
import hashlib
import tomllib
from pathlib import Path

import pytest
from tricycle_core import ExecutionContext, TaskStatus
from tricycle_core.errors import InvalidRequestError
from tricycle_reactionopt import ReactionOptPlugin, ScreeningRules, SubstrateScreeningRequest
from tricycle_reactionopt.screening import screen_substrates

Chem = pytest.importorskip("rdkit.Chem")

from tricycle_reactionopt.screening_rules import (  # noqa: E402
    SubstrateScreener,
    diene_site_reason,
    terminal_alkyl_branches,
)


@pytest.mark.parametrize(
    ("smiles", "ene", "diene"),
    [
        ("C=C", "accepted", "no_reactive_substructure"),
        ("C=CCC", "accepted", "no_reactive_substructure"),
        ("C=CCCC", "long_terminal_alkyl", "long_terminal_alkyl"),
        ("C=CC(C)C", "long_terminal_alkyl", "long_terminal_alkyl"),
        ("C=CC(C)(C)C", "long_terminal_alkyl", "long_terminal_alkyl"),
        ("C=CC=C", "accepted", "accepted"),
        ("C=C/C=C/CC", "accepted", "accepted"),
        ("C=C/C=C/CCC", "long_terminal_alkyl", "long_terminal_alkyl"),
        ("C=CC1CCCCC1", "accepted", "no_reactive_substructure"),
        ("C=CCCCO", "accepted", "no_reactive_substructure"),
        ("C=COCC", "accepted", "no_reactive_substructure"),
        ("C=COCCC", "long_terminal_alkyl", "long_terminal_alkyl"),
        ("C=C[C@H](O)CCC", "long_terminal_alkyl", "long_terminal_alkyl"),
        ("C=CCCCCC=C", "accepted", "no_reactive_substructure"),
        ("CC=CC", "unspecified_stereo", "unspecified_stereo"),
        ("C/C=C/C", "accepted", "no_reactive_substructure"),
        ("C=CC(C)O", "unspecified_stereo", "unspecified_stereo"),
        ("C=C[C@H](C)O", "accepted", "no_reactive_substructure"),
        ("C=C[C@@H](C)O", "accepted", "no_reactive_substructure"),
        ("C=CC#N", "accepted", "no_reactive_substructure"),
        ("C=CC#C", "accepted", "no_reactive_substructure"),
        ("C#C", "accepted", "no_reactive_substructure"),
        ("CC#CC", "accepted", "no_reactive_substructure"),
        ("CC#N", "no_reactive_substructure", "no_reactive_substructure"),
        ("CCCC#C", "long_terminal_alkyl", "long_terminal_alkyl"),
        ("N#CC=CC=C", "unspecified_stereo", "unspecified_stereo"),
        ("C=C/C=C/C#N", "accepted", "accepted"),
        ("C=CBr", "disallowed_element", "disallowed_element"),
        ("C=C[Si](C)(C)C", "disallowed_element", "disallowed_element"),
        ("C=CB(O)O", "disallowed_element", "disallowed_element"),
        ("C=C[NH3+]", "net_charge", "net_charge"),
        ("[CH]=C", "radical", "radical"),
        ("C=C[N+](C)(C)CC(=O)[O-]", "accepted", "no_reactive_substructure"),
        ("c1ccccc1", "accepted", "accepted"),
        ("C1=CC=CC1", "accepted", "accepted"),
        ("c1nncnn1", "accepted", "accepted"),
        ("c1ccc2cc3ccccc3cc2c1", "accepted", "accepted"),
        ("c1ccc2ccccc2c1", "accepted", "accepted"),
        ("C1=CC=CCC1", "accepted", "accepted"),
        ("c1ccoc1", "accepted", "accepted"),
        ("c1ccsc1", "accepted", "accepted"),
        ("C=N", "accepted", "no_reactive_substructure"),
        ("C=O", "no_reactive_substructure", "no_reactive_substructure"),
        ("C=S", "no_reactive_substructure", "no_reactive_substructure"),
        ("N=O", "no_reactive_substructure", "no_reactive_substructure"),
        ("O=CC=O", "no_reactive_substructure", "no_reactive_substructure"),
        ("CCO", "no_reactive_substructure", "no_reactive_substructure"),
        ("not-a-smiles", "invalid_smiles", "invalid_smiles"),
        ("", "invalid_smiles", "invalid_smiles"),
    ],
)
def test_rule_boundaries(smiles: str, ene: str, diene: str) -> None:
    decision = SubstrateScreener(ScreeningRules()).evaluate(smiles)
    assert (decision.ene_reason, decision.diene_reason) == (ene, diene)


def test_no_atom_limit_or_symmetry_requirement() -> None:
    molecule = "C=C" + "CO" * 12
    decision = SubstrateScreener(ScreeningRules()).evaluate(molecule)
    assert Chem.MolFromSmiles(molecule).GetNumHeavyAtoms() > 15
    assert decision.ene_reason == "accepted"


def test_branch_definition_is_independent_of_atom_order() -> None:
    molecule = Chem.MolFromSmiles("C=C[C@H](O)CCC")
    reversed_mol = Chem.RenumberAtoms(molecule, list(reversed(range(molecule.GetNumAtoms()))))
    assert [len(branch) for branch in terminal_alkyl_branches(molecule)] == [3]
    assert [len(branch) for branch in terminal_alkyl_branches(reversed_mol)] == [3]


def test_branched_limit_counts_all_carbons_not_longest_path() -> None:
    decision = SubstrateScreener(ScreeningRules(max_alkyl_carbons=3)).evaluate("C=CC(C)(C)C")
    assert decision.ene_reason == "long_terminal_alkyl"
    assert len(decision.alkyl_branches[0]) == 4


@pytest.mark.parametrize('smiles', ['C1C=CC=C1', 'c1nncnn1', 'c1ccc2cc3ccccc3cc2c1'])
def test_ring_dienes_are_independent_of_atom_order(smiles: str) -> None:
    molecule = Chem.MolFromSmiles(smiles)
    permuted = Chem.RenumberAtoms(molecule, list(reversed(range(molecule.GetNumAtoms()))))
    screener = SubstrateScreener(ScreeningRules())
    assert screener.evaluate(Chem.MolToSmiles(permuted, canonical=False)).diene_reason == 'accepted'


def test_ring_diene_admission_does_not_bypass_other_rules() -> None:
    screener = SubstrateScreener(ScreeningRules())
    assert screener.evaluate('CCCc1nncnn1').diene_reason == 'long_terminal_alkyl'
    assert screener.evaluate('Brc1nncnn1').diene_reason == 'disallowed_element'
    assert screener.evaluate('N#Cc1nncnn1').diene_reason == 'accepted'


def test_historical_stereo_diagnostic_does_not_relax_zinc_acceptance() -> None:
    screener = SubstrateScreener(ScreeningRules())
    assert screener.evaluate('CC=CC').ene_reason == 'unspecified_stereo'
    assert screener.evaluate_historical_connectivity('CC=CC').ene_reason == 'accepted'
    # Bypassing stereo must still expose the later ring rule for this diene role.
    assert screener.evaluate('C=C1C=COC1C(O)C').diene_reason == 'unspecified_stereo'
    assert screener.evaluate_historical_connectivity('C=C1C=COC1C(O)C').diene_reason == 'constrained_endocyclic_exocyclic_diene'


@pytest.mark.parametrize(('smiles', 'reason'), [
    ('C1=CC=CCC1', 'accepted'),  # A: cyclic diene
    ('C=C/C=C/c1ccccc1', 'accepted'),  # B: remote phenyl must not veto the site
    ('CC1(F)C(c2ccccc2)=NN=C1c1ccccc1', 'accepted'),  # C: C=N-N=C
    ('C=C1C=COC1', 'constrained_endocyclic_exocyclic_diene'),  # D
    ('Cc1ccc(C)n1Cc1ccco1', 'accepted'),  # E: furan with remote pyrrole
    ('n1nc2c(o1)S#S2', 'accepted'),  # F: fused model from the historical corpus
])
def test_user_reviewed_ring_examples(smiles: str, reason: str) -> None:
    molecule = Chem.MolFromSmiles(smiles)
    screener = SubstrateScreener(ScreeningRules())
    for order in (list(range(molecule.GetNumAtoms())),
                  list(reversed(range(molecule.GetNumAtoms())))):
        permuted = Chem.RenumberAtoms(molecule, order)
        assert screener.evaluate(Chem.MolToSmiles(permuted, canonical=False)).diene_reason == reason


def test_blocked_site_does_not_veto_a_second_valid_site() -> None:
    smiles = 'C=C1C=CC(=O)N1C=CC=C'
    molecule = Chem.MolFromSmiles(smiles)
    Chem.Kekulize(molecule)
    screener = SubstrateScreener(ScreeningRules())
    paths = molecule.GetSubstructMatches(screener.diene)
    reasons = {diene_site_reason(molecule, path) for path in paths}
    assert reasons == {'accepted', 'constrained_endocyclic_exocyclic_diene'}
    assert all(diene_site_reason(molecule, path) == diene_site_reason(molecule, path[::-1])
               for path in paths)
    assert screener.evaluate_historical_connectivity(smiles).diene_reason == 'accepted'


@pytest.mark.parametrize('smiles', ['C=C1C=COC1', 'C=C1C=COC1=O', 'C=C1C=CCCCC1'])
def test_constrained_site_gate_is_local_and_not_a_ring_size_threshold(smiles: str) -> None:
    decision = SubstrateScreener(ScreeningRules()).evaluate_historical_connectivity(smiles)
    assert decision.diene_reason == 'constrained_endocyclic_exocyclic_diene'


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"source_dir": "data", "rules": {"max_alkyl_carbons": True}},
        {"source_dir": "data", "max_records": 0},
        {"source_dir": "data", "input_glob": "../*.smi"},
        {"source_dir": "data", "max_heavy_atoms": 10},
        {"source_dir": "data", "rules": {"allowed_elements": "CHON"}},
        {"source_dir": "data", "rules": {"version": "unknown"}},
        {"source_dir": "data", "rules": {"version": "da-substrates-v1"}},
        {"source_dir": "data", "rules": {"version": "da-substrates-v2"}},
        {"source_dir": "data", "rules": {"allowed_elements": ["C", "Br"]}},
    ],
)
def test_invalid_requests(payload: dict) -> None:
    with pytest.raises(InvalidRequestError):
        SubstrateScreeningRequest.from_mapping(payload)


def test_request_round_trip_and_offline_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = SubstrateScreeningRequest("not-mounted")
    assert SubstrateScreeningRequest.from_mapping(request.to_dict()) == request
    monkeypatch.setattr(Path, "glob", lambda *args: pytest.fail("planning accessed source"))
    plugin = ReactionOptPlugin()
    context = ExecutionContext("screen-test", tmp_path, dry_run=True)
    plan = plugin.plan("screen-substrates", request.to_dict(), context)
    result = plugin.execute_substrate_screening(request, context, plan)
    assert result.status == TaskStatus.PLANNED
    assert not list(tmp_path.iterdir())
    assert str(tmp_path / "runs") in plan.parameters["output_dir"]


def _fixture(tmp_path: Path) -> tuple[Path, bytes]:
    source = tmp_path / "source" / "AA"
    source.mkdir(parents=True)
    raw = b"smiles zinc_id\nC=C 000001\nC=CCCC 000002\nC=CC=C 000003\nC=C 000004\n"
    (source / "AAAA.smi").write_bytes(raw)
    return source.parent, raw


def test_streaming_retains_ids_duplicates_and_source_hashes(tmp_path: Path) -> None:
    source, raw = _fixture(tmp_path)
    request = SubstrateScreeningRequest(str(source))
    result = screen_substrates(request, workdir=tmp_path, output_dir=tmp_path / "output")
    output = Path(result["output_dir"])
    assert result["complete"] is True
    assert result["counts"]["ene"] == {"accepted": 3, "long_terminal_alkyl": 1}
    with (output / "ene.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [row["zinc_id"] for row in rows] == ["000001", "000003", "000004"]
    assert rows[0]["structure_id"] == rows[2]["structure_id"]
    assert rows[1]["source_line"] == "4"
    with (output / "inputs.csv").open() as handle:
        inventory = list(csv.DictReader(handle))
    assert inventory[0]["sha256"] == hashlib.sha256(raw).hexdigest()
    for role in ("ene", "diene"):
        assert sum(result["counts"][role].values()) == result["records_processed"]
    with pytest.raises(FileExistsError):
        screen_substrates(request, workdir=tmp_path, output_dir=tmp_path / "output")


def test_probe_never_claims_complete_source(tmp_path: Path) -> None:
    source, raw = _fixture(tmp_path)
    result = screen_substrates(
        SubstrateScreeningRequest(str(source), max_records=2),
        workdir=tmp_path,
        output_dir=tmp_path / "probe",
    )
    assert result["status"] == "partial"
    assert result["complete"] is False
    with (Path(result["output_dir"]) / "inputs.csv").open() as handle:
        item = next(csv.DictReader(handle))
    assert item["fully_read"] == "False"
    assert item["sha256"] == hashlib.sha256(b"".join(raw.splitlines(keepends=True)[:3])).hexdigest()


def test_streaming_uses_revised_ring_and_triple_scope(tmp_path: Path) -> None:
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'new.smi').write_text(
        'smiles zinc_id\nC1C=CC=C1 01\nc1nncnn1 02\nc1ccc2cc3ccccc3cc2c1 03\n'
        'C=CC#N 04\nCC#CC 05\nCC#N 06\nC=O 07\nC=S 08\n'
    )
    request = SubstrateScreeningRequest(str(source), input_glob='*.smi')
    result = screen_substrates(request, workdir=tmp_path, output_dir=tmp_path / 'out')
    destination = Path(result['output_dir'])
    with (destination / 'ene.csv').open() as stream:
        assert [row['zinc_id'] for row in csv.DictReader(stream)] == ['01', '02', '03', '04', '05']
    with (destination / 'diene.csv').open() as stream:
        assert [row['zinc_id'] for row in csv.DictReader(stream)] == ['01', '02', '03']
    assert result['complete'] is True
    assert result['rules']['version'] == 'da-substrates-v3'


def test_bad_record_preserves_failure_evidence(tmp_path: Path) -> None:
    source, _ = _fixture(tmp_path)
    (source / "AA" / "AAAA.smi").write_text("smiles zinc_id\nC=C 001\nbroken\n")
    with pytest.raises(InvalidRequestError, match="expected two fields"):
        screen_substrates(
            SubstrateScreeningRequest(str(source)), workdir=tmp_path, output_dir=tmp_path / "bad"
        )
    summary = tomllib.loads((tmp_path / "bad/screening/summary.toml").read_text())
    assert summary["status"] == "failed"
    assert summary["complete"] is False
    assert summary["records_processed"] == 1
