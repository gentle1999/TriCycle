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
    benzene_ring_atoms,
    diene_site_reason,
    site_equivalence_classes,
    terminal_alkyl_branches,
    terminal_alkyl_radius,
)


@pytest.mark.parametrize(
    ("smiles", "ene", "diene"),
    [
        ("C=C", "accepted", "no_reactive_substructure"),
        ("C=CCC", "accepted", "no_reactive_substructure"),
        ("C=CCCC", "long_terminal_alkyl", "long_terminal_alkyl"),
        ("C=CC(C)C", "accepted", "no_reactive_substructure"),
        ("C=CC(C)(C)C", "accepted", "no_reactive_substructure"),
        ("C=CC=C", "classified_as_diene", "accepted"),
        ("C=C/C=C/CC", "classified_as_diene", "accepted"),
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
        ("C=CC#C", "too_many_ene_sites", "too_many_ene_sites"),
        ("C#C", "accepted", "no_reactive_substructure"),
        ("CC#CC", "accepted", "no_reactive_substructure"),
        ("CC#N", "no_reactive_substructure", "no_reactive_substructure"),
        ("CCCC#C", "long_terminal_alkyl", "long_terminal_alkyl"),
        ("N#CC=CC=C", "unspecified_stereo", "unspecified_stereo"),
        ("C=C/C=C/C#N", "classified_as_diene", "accepted"),
        ("C=CBr", "disallowed_element", "disallowed_element"),
        ("C=C[Si](C)(C)C", "disallowed_element", "disallowed_element"),
        ("C=CB(O)O", "disallowed_element", "disallowed_element"),
        ("C=C[NH3+]", "net_charge", "net_charge"),
        ("[CH]=C", "radical", "radical"),
        ("C=C[N+](C)(C)CC(=O)[O-]", "accepted", "no_reactive_substructure"),
        ("c1ccccc1", "no_reactive_substructure", "no_reactive_substructure"),
        ("C1=CC=CC1", "classified_as_diene", "accepted"),
        ("c1nncnn1", "too_many_diene_sites", "too_many_diene_sites"),
        ("c1ccc2cc3ccccc3cc2c1", "no_reactive_substructure", "no_reactive_substructure"),
        ("c1ccc2ccccc2c1", "no_reactive_substructure", "no_reactive_substructure"),
        ("C1=CC=CCC1", "classified_as_diene", "accepted"),
        ("c1ccoc1", "classified_as_diene", "accepted"),
        ("c1ccsc1", "classified_as_diene", "accepted"),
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


@pytest.mark.parametrize(('smiles', 'radius'), [
    ('C=CC', 1), ('C=CCC', 2), ('C=CC(C)C', 2), ('C=CC(C)(C)C', 2),
    ('C=CCCC', 3), ('C=CCC(C)C', 3), ('C=CCC(C)(C)C', 3),
    ('C=COC(C)C', 2), ('C=COCCC', 3), ('C=CNCCC', 3),
])
def test_terminal_alkyl_radius_is_rooted_at_attachment(smiles: str, radius: int) -> None:
    molecule = Chem.MolFromSmiles(smiles)
    for candidate in (molecule, Chem.AddHs(molecule), Chem.RenumberAtoms(
            molecule, list(reversed(range(molecule.GetNumAtoms()))))):
        branches = terminal_alkyl_branches(candidate)
        assert max(terminal_alkyl_radius(candidate, branch) for branch in branches) == radius
    screener = SubstrateScreener(ScreeningRules())
    reason = screener.evaluate(smiles).ene_reason
    assert reason == ('accepted' if radius <= 2 else 'long_terminal_alkyl')


def test_terminal_alkyl_radius_threshold_is_configurable() -> None:
    assert SubstrateScreener(ScreeningRules(max_alkyl_radius=3)).evaluate(
        'C=CCC(C)(C)C').ene_reason == 'accepted'
    assert SubstrateScreener(ScreeningRules(max_alkyl_radius=1)).evaluate(
        'C=CC(C)(C)C').ene_reason == 'long_terminal_alkyl'
    assert SubstrateScreener(ScreeningRules(max_alkyl_radius=0)).evaluate(
        'C=CC').ene_reason == 'long_terminal_alkyl'


@pytest.mark.parametrize(('smiles', 'radius'), [
    ('C=CC(F)(F)F', 1),
    ('C=CC(F)(F)C(F)(F)F', 2),
    ('C=CC(F)(F)C(F)(F)C(F)(F)F', 3),
    ('C=CC(F)(C(F)(F)F)C(F)(F)F', 2),
    ('C=CC(C(F)(F)F)(C(F)(F)F)C(F)(F)F', 2),
    ('C=CCCCF', 3),
    ('C=COC(F)(F)C(F)(F)C(F)(F)F', 3),
    ('C=C/C=C/C(F)(F)C(F)(F)C(F)(F)F', 3),
])
def test_fluorinated_alkyl_carbon_layers(smiles: str, radius: int) -> None:
    molecule = Chem.MolFromSmiles(smiles)
    variants = (molecule, Chem.AddHs(molecule), Chem.RenumberAtoms(
        molecule, list(reversed(range(molecule.GetNumAtoms())))))
    for candidate in variants:
        branches = terminal_alkyl_branches(candidate)
        assert branches
        assert all(candidate.GetAtomWithIdx(i).GetAtomicNum() == 6
                   for branch in branches for i in branch)
        assert max(terminal_alkyl_radius(candidate, branch) for branch in branches) == radius
    decision = SubstrateScreener(ScreeningRules()).evaluate(smiles)
    reason = decision.diene_reason if 'C=C/C=C/' in smiles else decision.ene_reason
    assert reason == ('accepted' if radius <= 2 else 'long_terminal_alkyl')


@pytest.mark.parametrize('smiles', [
    'C=CCCCO', 'C=CCCCCl', 'C=CC(F)(F)C(F)(F)C(F)(F)O',
    'C=CCCCCC=C', 'C=CC1(F)CCCCC1',
])
def test_fluoroalkyl_extension_preserves_other_branch_boundaries(smiles: str) -> None:
    # Two attachments, a non-F functional terminus, and rings remain outside R07.
    assert SubstrateScreener(ScreeningRules()).evaluate(smiles).ene_reason == 'accepted'


def test_superseded_rules_are_not_reinterpreted() -> None:
    with pytest.raises(InvalidRequestError, match='unsupported screening rules version'):
        ScreeningRules(version='da-substrates-v7')


@pytest.mark.parametrize('smiles', ['C1C=CC=C1', 'c1ccoc1', 'C=C/C=C/C=C'])
def test_ring_dienes_are_independent_of_atom_order(smiles: str) -> None:
    molecule = Chem.MolFromSmiles(smiles)
    permuted = Chem.RenumberAtoms(molecule, list(reversed(range(molecule.GetNumAtoms()))))
    screener = SubstrateScreener(ScreeningRules())
    assert screener.evaluate(Chem.MolToSmiles(permuted, canonical=False)).diene_reason == 'accepted'


def test_ring_diene_admission_does_not_bypass_other_rules() -> None:
    screener = SubstrateScreener(ScreeningRules())
    assert screener.evaluate('CCCc1ccoc1').diene_reason == 'long_terminal_alkyl'
    assert screener.evaluate('Brc1ccoc1').diene_reason == 'disallowed_element'
    assert screener.evaluate('N#Cc1ccoc1').diene_reason == 'accepted'


def test_historical_stereo_diagnostic_does_not_relax_zinc_acceptance() -> None:
    screener = SubstrateScreener(ScreeningRules())
    assert screener.evaluate('CC=CC').ene_reason == 'unspecified_stereo'
    assert screener.evaluate_historical_connectivity('CC=CC').ene_reason == 'accepted'
    # Isolate the stereo/ring boundary from the project single-site cap.
    screener = SubstrateScreener(ScreeningRules(max_ene_sites=2, max_total_sites=2))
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
def test_reviewed_ring_topology_is_separate_from_new_site_limits(smiles: str, reason: str) -> None:
    molecule = Chem.MolFromSmiles(smiles)
    screener = SubstrateScreener(ScreeningRules())
    for order in (list(range(molecule.GetNumAtoms())),
                  list(reversed(range(molecule.GetNumAtoms())))):
        permuted = Chem.RenumberAtoms(molecule, order)
        sites = screener.reactive_sites(permuted)
        if reason == 'accepted':
            assert sites.diene
        else:
            assert not sites.diene and reason in sites.blocked_diene_reasons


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
    sites = screener.reactive_sites(Chem.MolFromSmiles(smiles))
    assert sites.diene and 'constrained_endocyclic_exocyclic_diene' in sites.blocked_diene_reasons


@pytest.mark.parametrize('smiles', ['C=C1C=COC1', 'C=C1C=COC1=O', 'C=C1C=CCCCC1'])
def test_constrained_site_gate_is_local_and_not_a_ring_size_threshold(smiles: str) -> None:
    decision = SubstrateScreener(ScreeningRules(max_ene_sites=2, max_total_sites=2)).evaluate_historical_connectivity(smiles)
    assert decision.diene_reason == 'constrained_endocyclic_exocyclic_diene'


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"source_dir": "data", "rules": {"max_alkyl_radius": True}},
        {"source_dir": "data", "rules": {"max_alkyl_radius": -1}},
        {"source_dir": "data", "rules": {"max_alkyl_carbons": 2}},
        {"source_dir": "data", "max_records": 0},
        {"source_dir": "data", "input_glob": "../*.smi"},
        {"source_dir": "data", "max_heavy_atoms": 10},
        {"source_dir": "data", "rules": {"allowed_elements": "CHON"}},
        {"source_dir": "data", "rules": {"version": "unknown"}},
        {"source_dir": "data", "rules": {"version": "da-substrates-v1"}},
        {"source_dir": "data", "rules": {"version": "da-substrates-v2"}},
        {"source_dir": "data", "rules": {"version": "da-substrates-v3"}},
        {"source_dir": "data", "rules": {"version": "da-substrates-v4"}},
        {"source_dir": "data", "rules": {"version": "da-substrates-v5"}},
        {"source_dir": "data", "rules": {"version": "da-substrates-v6"}},
        {"source_dir": "data", "rules": {"max_total_sites": True}},
        {"source_dir": "data", "rules": {"max_total_sites": 0}},
        {"source_dir": "data", "rules": {"max_ene_sites": True}},
        {"source_dir": "data", "rules": {"max_diene_sites": 0}},
        {"source_dir": "data", "rules": {"allowed_elements": ["C", "Br"]}},
        {"source_dir": "data", "workers": 0},
        {"source_dir": "data", "workers": True},
        {"source_dir": "data", "workers": 2, "max_records": 5},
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


def test_parallel_matches_serial_csv_bytes_and_counts(tmp_path: Path) -> None:
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'z.smi').write_text('smiles zinc_id\nC=C1C=COC1 01\nC=C/C=C/c1ccccc1 02\n')
    (source / 'a.smi').write_text('smiles zinc_id\nC=C 03\nC=CCCC 04\nC=C 05\n')
    serial = screen_substrates(SubstrateScreeningRequest(str(source), input_glob='*.smi'),
                               workdir=tmp_path, output_dir=tmp_path / 'serial')
    parallel = screen_substrates(SubstrateScreeningRequest(str(source), input_glob='*.smi', workers=2),
                                 workdir=tmp_path, output_dir=tmp_path / 'parallel')
    assert parallel['complete'] and parallel['counts'] == serial['counts']
    assert parallel['records_processed'] == 5
    for name in ('ene.csv', 'diene.csv', 'inputs.csv'):
        assert (Path(serial['output_dir']) / name).read_bytes() == (Path(parallel['output_dir']) / name).read_bytes()


def test_parallel_failure_preserves_failed_task_and_shards(tmp_path: Path) -> None:
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'a.smi').write_text('wrong header\nC=C 01\n')
    (source / 'b.smi').write_text('smiles zinc_id\nC=C 02\n')
    request = SubstrateScreeningRequest(str(source), input_glob='*.smi', workers=2)
    with pytest.raises(InvalidRequestError):
        screen_substrates(request, workdir=tmp_path, output_dir=tmp_path / 'output')
    summary = tomllib.loads((tmp_path / 'output/screening/summary.toml').read_text())
    assert summary['status'] == 'failed' and not summary['complete']
    assert (tmp_path / 'output/screening/shards/000000/screening/summary.toml').exists()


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
    assert result["counts"]["ene"] == {"accepted": 2, "long_terminal_alkyl": 1, "classified_as_diene": 1}
    with (output / "ene.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [row["zinc_id"] for row in rows] == ["000001", "000004"]
    assert rows[0]["structure_id"] == rows[1]["structure_id"]
    assert rows[1]["source_line"] == "5"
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
        assert [row['zinc_id'] for row in csv.DictReader(stream)] == ['04', '05']
    with (destination / 'diene.csv').open() as stream:
        assert [row['zinc_id'] for row in csv.DictReader(stream)] == ['01']
    assert result['complete'] is True
    assert result['rules']['version'] == 'da-substrates-v8'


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


def test_diene_doubles_are_not_independent_ene_sites_and_roles_are_exclusive():
    screener = SubstrateScreener(ScreeningRules())
    for smiles, counts in [('C=CC=C', (0, 1)), ('C=C/C=C/C=C', (0, 1))]:
        decision = screener.evaluate(smiles)
        assert (decision.ene_site_count, decision.diene_site_count) == counts
        assert (decision.ene_reason, decision.diene_reason) == ('classified_as_diene', 'accepted')


def test_site_limits_reject_the_whole_molecule_and_count_inequivalent_sites():
    screener = SubstrateScreener(ScreeningRules())
    two_ene = screener.evaluate('C=CCCCCC=C')
    assert two_ene.ene_reason == 'accepted' and two_ene.ene_site_count == 1
    for smiles, reason, counts in [('C=CC(CC=C)CCC=C', 'too_many_ene_sites', (3, 0)),
                                   ('C=C/C=C/C=C/C=C/F', 'too_many_diene_sites', (0, 3)),
                                   ('C=CC=COC(CC=C)(CCC=C)CCCC=C', 'too_many_ene_sites', (3, 1))]:
        decision = screener.evaluate(smiles)
        assert decision.ene_reason == decision.diene_reason == reason
        assert (decision.ene_site_count, decision.diene_site_count) == counts
    # Preserve both raw paths, but symmetry-related central bonds share a class.
    sites = screener.reactive_sites(Chem.MolFromSmiles('C1=CC=C1'))
    assert len(sites.diene) == 2 and not sites.ene
    assert sites.diene_site_count == 1
    assert {frozenset(path) for path in sites.diene} == {frozenset(range(4))}


@pytest.mark.parametrize(('smiles', 'counts', 'reason'), [
    ('C=CC(C=C)C=C', (1, 0), 'accepted'),
    ('C=C/C=C/C=C', (0, 1), 'accepted'),
    ('C=CCOC=C', (2, 0), 'too_many_ene_sites'),
    ('c1nncnn1', (0, 2), 'too_many_diene_sites'),
    ('C=C/C=C/OCC=C', (1, 1), 'too_many_total_sites'),
    ('C=C/C=C/OC(C=C)C=C', (1, 1), 'too_many_total_sites'),
])
def test_project_requires_exactly_one_site_class_in_total(smiles, counts, reason):
    decision = SubstrateScreener(ScreeningRules()).evaluate(smiles)
    assert (decision.ene_site_count, decision.diene_site_count) == counts
    if reason == 'accepted':
        role = 'ene' if counts[0] else 'diene'
        assert getattr(decision, f'{role}_reason') == reason
        assert sum(counts) == 1
    else:
        assert decision.ene_reason == decision.diene_reason == reason


def test_total_class_bound_is_serialized_and_enforced_separately():
    rules = ScreeningRules(max_ene_sites=2, max_diene_sites=2, max_total_sites=1)
    assert ScreeningRules.from_mapping(rules.to_dict()) == rules
    decision = SubstrateScreener(rules).evaluate('C=C/C=C/OCC=C')
    assert decision.ene_reason == decision.diene_reason == 'too_many_total_sites'


@pytest.mark.parametrize(('smiles', 'ene', 'diene'), [
    ('c1nncnn1', 0, 2),
    ('C=CC(C=C)C=C', 1, 0),
    ('C=C/C=C/C=C', 0, 1),
    ('C=C/C=C/C=C/C=C', 0, 2),
    ('C=C[13CH2]CC=C', 2, 0),
    ('C=C[C@H](F)[C@H](F)C=C', 2, 0),
    ('C=C[C@H](F)[C@@H](F)C=C', 1, 0),
    ('C=C.C=C', 1, 0),
])
def test_symmetry_counts_preserve_isotopes_stereo_and_disconnected_graphs(smiles, ene, diene):
    sites = SubstrateScreener(ScreeningRules()).reactive_sites(Chem.MolFromSmiles(smiles))
    assert (sites.ene_site_count, sites.diene_site_count) == (ene, diene)


@pytest.mark.parametrize('smiles', [
    'c1nncnn1', 'C=CC(CC=C)CCC=C', 'C1=CC=C1',
    'C=C[C@H](F)[C@H](F)C=C', 'C=C[C@H](F)[C@@H](F)C=C',
    'C=C[13CH2]CC=C', 'C=C.C=C',
])
def test_path_classes_agree_with_exhaustive_stereochemical_automorphisms(smiles):
    parent = Chem.MolFromSmiles(Chem.MolToSmiles(Chem.MolFromSmiles(smiles)))
    sites = SubstrateScreener(ScreeningRules()).reactive_sites(parent)
    mappings = parent.GetSubstructMatches(parent, uniquify=False, useChirality=True, maxMatches=0)
    for paths, actual in [(sites.ene, sites.ene_classes), (sites.diene, sites.diene_classes)]:
        unseen = set(paths)
        expected = []
        while unseen:
            path = min(unseen)
            images = {tuple(mapping[i] for i in path) for mapping in mappings}
            group = tuple(sorted(p for p in unseen if p in images or p[::-1] in images))
            unseen.difference_update(group)
            expected.append(group)
        assert actual == tuple(sorted(expected))


def test_equal_atom_ranks_do_not_imply_equivalent_paths():
    # Cubane has a single atom orbit, but four-atom walks can have different
    # endpoint distances. Position-colored graph identities must distinguish them.
    parent = Chem.MolFromSmiles('C12C3C4C1C5C2C3C45')
    assert len(set(Chem.CanonicalRankAtoms(parent, breakTies=False))) == 1
    paths = set()
    for start in range(parent.GetNumAtoms()):
        def extend(path):
            if len(path) == 4:
                paths.add(min(path, path[::-1]))
                return
            for neighbor in parent.GetAtomWithIdx(path[-1]).GetNeighbors():
                if neighbor.GetIdx() not in path:
                    extend((*path, neighbor.GetIdx()))
        extend((start,))
    classes = site_equivalence_classes(parent, tuple(sorted(paths)))
    assert len(classes) == 2


def test_source_atom_maps_do_not_break_site_equivalence():
    parent = Chem.MolFromSmiles('[CH2:17]=[CH:9]CCC[CH:20]=[CH2:2]')
    sites = SubstrateScreener(ScreeningRules()).reactive_sites(parent)
    assert len(sites.ene) == 2 and sites.ene_site_count == 1


def test_site_counts_are_independent_of_source_atom_numbering():
    screener = SubstrateScreener(ScreeningRules())
    for smiles in ['C=C/C=C/C=C', 'c1nncnn1', 'C=C/C=C/OC(C=C)C=C']:
        molecule = Chem.MolFromSmiles(smiles)
        expected = screener.reactive_sites(molecule)
        for order in [list(reversed(range(molecule.GetNumAtoms()))),
                      list(range(1, molecule.GetNumAtoms())) + [0]]:
            renumbered = Chem.RenumberAtoms(molecule, order)
            assert screener.reactive_sites(renumbered) == expected


@pytest.mark.parametrize(('smiles', 'count'), [
    ('c1ccccc1', 1), ('c1ccc2ccccc2c1', 2), ('c1ccc2cc3ccccc3cc2c1', 3),
    ('c1ccncc1', 0), ('C1=CC=CCC1', 0), ('c1ccoc1', 0),
])
def test_aromatic_six_carbon_cycles_survive_kekulization(smiles, count):
    molecule = Chem.MolFromSmiles(smiles)
    rings = benzene_ring_atoms(molecule)
    assert len(rings) == count
    Chem.Kekulize(molecule)
    assert benzene_ring_atoms(molecule) == rings
    query = Chem.MolFromSmarts('[#6+0,#7+0]=[#6+0,#7+0]-[#6+0,#7+0]=[#6+0,#7+0]')
    for path in molecule.GetSubstructMatches(query):
        if any(set(path) <= ring for ring in rings):
            assert diene_site_reason(molecule, path) == 'benzene_ring_site'


@pytest.mark.parametrize(('smiles', 'ene_count', 'diene_count', 'role'), [
    ('C=Cc1ccccc1', 1, 0, 'ene'),
    ('C=C/C=C/c1ccccc1', 0, 1, 'diene'),
    ('c1ccc2ccccc2c1', 0, 0, None),
    ('c1ccc2cc3ccccc3cc2c1', 0, 0, None),
    ('CC1(F)C(c2ccccc2)=NN=C1c1ccccc1', 0, 1, 'diene'),
])
def test_diene_cannot_borrow_a_benzene_double_bond(smiles, ene_count, diene_count, role):
    screener = SubstrateScreener(ScreeningRules())
    decision = screener.evaluate(smiles)
    assert (decision.ene_site_count, decision.diene_site_count) == (ene_count, diene_count)
    for name in ['ene', 'diene']:
        assert (getattr(decision, f'{name}_reason') == 'accepted') == (name == role)
