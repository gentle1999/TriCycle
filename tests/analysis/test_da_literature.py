"""Protect reaction roles and identity resolution in offline literature extraction."""

import csv

import pytest
from rdkit import Chem
from rdkit.Chem import rdChemReactions

from analysis.literature.amadar_inventory import numbering, parse_ts, plain_graph
from analysis.literature.coordinate_benchmarks import db_record, observed_da_match
from analysis.literature.da_space import canonical, coded_substrate, da_roles, resonance_forms
from analysis.literature.expansion import gaussian_ground_state, retro_candidates
from analysis.literature.experimental_table import validate_curated, validate_fits
from analysis.literature.positioned_ts import parse_positioned
from analysis.literature.reaction_qm import addition_energies, classify_batch, isolated_da
from analysis.literature.reaction_table import (
    aggregate,
    amadar_source_observation,
    benchmark_observation,
    coordinate_pathway_observation,
    csv_table,
    intermolecular_pathway_observation,
    native_ts_scheme_observation,
    reaction_qm_scope,
    scheme_observation,
    thermochemistry_observation,
)
from analysis.literature.ts_inventory import parse_blocks


def test_native_amadar_blocks_preserve_exponents_and_reject_duplicate_or_damaged_rows():
    text = 'Header\nTS 7\tImaginary frequency = 500.12i\nGeometry\nC 6.2e-05 -1.0 2\nH 1 .2 -3E-2\n.....\n'
    rows = parse_ts(text)
    assert rows[0]['source_TS_number'] == 7
    assert rows[0]['coordinates'][0] == ['C', '6.2e-05', '-1.0', '2']
    assert rows[0]['imaginary_frequency_magnitude'] == 500.12
    for damaged in (text + text, text.replace('H 1 .2 -3E-2', 'H 1 INVALID -3E-2'),
                    text.replace('500.12i', '0i')):
        with pytest.raises(ValueError):
            parse_ts(damaged)


def test_native_amadar_numbering_requires_unique_both_sides():
    assert numbering('Number ID\n1 Rx1001p1\n2 Rx1006p2\n') == {1: 'Rx1001p1', 2: 'Rx1006p2'}
    for damaged in ('Number ID\n1 Rx1001p1\n1 Rx1006p2',
                    'Number ID\n1 Rx1001p1\n2 Rx1001p1', 'Number ID\n1 UNKNOWN'):
        with pytest.raises(ValueError):
            numbering(damaged)


def test_TS_graph_audit_retains_attached_hydrogen_counts_when_ignoring_bond_order():
    source = Chem.MolFromSmiles('CC=O')
    query = plain_graph(source)
    explicit = plain_graph(Chem.AddHs(source), explicit_hydrogens=True)
    assert explicit.HasSubstructMatch(query)
    # Both heavy graphs are C-C-O. H counts distinguish aldehyde and alcohol,
    # preventing a chemically wrong site mapping in a partially bonded TS.
    assert not plain_graph(Chem.MolFromSmiles('CCO')).HasSubstructMatch(query)


def test_numbered_TS_presence_cannot_promote_an_unreviewed_mechanism():
    row = {'source_TS_number': 1, 'product_smiles': 'C1=CCCCC1',
           'scope_status': 'pending_individual_concerted_pathway_audit',
           'source_reactants': ['C=C', 'C=CC=C'], 'source_graph_matches': [{'topology':'intermolecular'}],
           'raw_source_record': {'SMILES(Cycloadduct)': 'C1=CCCCC1',
                                 'SMILES(Reactant1)': 'C=C', 'SMILES(Reactant2)': 'C=CC=C'}}
    amadar_source_observation(row)
    with pytest.raises(ValueError, match='TS alone'):
        amadar_source_observation({**row,'scope_status':'reported_concerted_uncatalyzed'})
    with pytest.raises(ValueError, match='independent source endpoint'):
        amadar_source_observation({**row,'product_smiles':'CC'})


def test_observed_endpoint_match_handles_hetero_DA_and_aryne_resonance():
    matches = observed_da_match(
        ["c1ccccc#1", "Cc1nnc(C)nn1"],
        "C[C@]12N=N[C@](C)(N=N1)c1ccccc12",
    )
    assert matches
    assert {(r["ene_connectivity"], r["diene_connectivity"]) for r in matches} == {
        ("c1ccccc#1", "Cc1nnc(C)nn1"),
    }
    assert not observed_da_match(["C=CC=CC=C"], "C1=CCCC=C1")
    assert not observed_da_match(["C=C", "C=C"], "C1CCC1")


def test_imine_H_and_charge_resonance_do_not_change_observed_atoms():
    assert observed_da_match(
        ["[H]/N=C1/CCCC1=C=CCCC#C"], "C1=C2CCC=C2C2=C(CCC2)N1",
    )
    assert observed_da_match(
        ["C=CCCCC(C)=[N+]=[N+]=c1cc[cH-]cc1"],
        "CC1=[N+]2N=C3C=CC=C[C@@H]3C[C@H]2CCC1",
    )


def test_benchmark_reference_keeps_signed_stoichiometry_and_no_shared_TS_promotion():
    text = "ref 1.23\nmolc 1.0 0 1\nC 0.0 0.0 0.0\nend\nmolc -1.0 0 1\nC 1.0 0.0 0.0\nend\n"
    energy, molecules = db_record(text)
    assert energy == 1.23 and sorted(molecules.values()) == [-1, 1]
    with pytest.raises(ValueError, match="unterminated"):
        db_record(text.removesuffix("end\n"))
    row = {
        "energy_units": "kcal/mol", "source_graph_match": True,
        "scope_status": "reported_concerted_uncatalyzed", "shared_TS_other_channels": [],
        "topology": "intermolecular", "ene_smiles": "C=C", "diene_smiles": "C=CC=C",
        "product_smiles": "C1=CCCCC1", "activation_value": 8.1,
        "reverse_activation_value": 43.77, "reaction_energy_value": -35.66,
        "raw_source_record": {"DA_graph_matches": [{"topology": "intermolecular"}],
                              "forward_barrier": "8.10", "reverse_barrier": "43.77",
                              "reaction_energy": "-35.66", "reactants": [{"smiles": "C=C"}, {"smiles": "C=CC=C"}],
                              "products": [{"smiles": "C1=CCCCC1"}]},
    }
    benchmark_observation(row)
    with pytest.raises(ValueError, match="Shared TS"):
        benchmark_observation({**row, "shared_TS_other_channels": ["6plus4"]})
    with pytest.raises(ValueError, match="source"):
        benchmark_observation({**row, "activation_value": 43.77})


def test_positioned_TS_columns_cross_pages_without_mixing_paths():
    def line(top, *segments):
        return {
            "top": top, "text": " ".join(text for _, text in segments),
            "chars": [[char, start + i, start + i + 1]
                      for start, text in segments for i, char in enumerate(text)],
        }

    payload = {"pages": [
        {"page": 11, "lines": [
            line(50, (50, "SECTION 4. Source table")),
            line(100, (175, "HF = -1.234"), (355, "HF = -2.345")),
            line(110, (175, "ZPVE = 0.123"), (355, "ZPVE = 0.234")),
            line(120, (175, "2"), (355, "2")),
            line(130, (175, "6 0.000 0.000 0.000"), (355, "C 1.000 0.000 0.000")),
        ]},
        {"page": 12, "lines": [
            line(70, (175, "1 0.000 0.000 1.000"), (355, "H 1.000 0.000 1.000")),
            line(80, (71, "1")),
        ]},
    ]}
    spec = {
        "max_top": 790, "character_gap": 0.7, "row_tolerance": 2,
        "ignored_label_pattern": "see above", "numeric_token_joins": [],
        "sections": {"4": {"columns": [[170, 350], [350, 540]],
                           "pathways": ["cis", "trans"], "case_bounds": [65, 94],
                           "case_pattern": r"^(\d+)\b"}},
        "expected_counts_by_section": {"4": 2},
    }
    left, right = parse_positioned(payload, spec)
    assert left["source_label"] == "1 cis" and right["source_label"] == "1 trans"
    assert left["coordinates"][0] == ["C", "0.000", "0.000", "0.000"]
    assert right["coordinates"][-1] == ["H", "1.000", "0.000", "1.000"]
    assert left["page_end"] == right["page_end"] == 12
    assert left["electronic_energy_hartree"] == -1.234
    assert left["zpve_hartree"] == 0.123
    assert "activation_value" not in left and "reported_imaginary_frequency_count" not in left
    payload["pages"][-1]["lines"].append(line(90, (71, "2")))
    with pytest.raises(ValueError, match="ambiguous"):
        parse_positioned(payload, spec)
    payload["pages"][-1]["lines"].pop()
    payload["pages"][-1]["lines"].pop(0)
    with pytest.raises(ValueError, match="Incomplete"):
        parse_positioned(payload, spec)


def test_ts_transcription_preserves_repeated_labels_and_absolute_energy():
    text = (
        "PDF PAGE 9\nR1 Substituent\nTS_R1--CH3\n"
        "E(RM062X)= -555.51498170 a.u.\nImaginary Freq = 1\n"
        "C 0.000 0.000 0.000\nPDF PAGE 10\nH 1.000 0.000 0.000\n"
        "R2 Substituent\nTS_R1--CH3\nE(RM062X)= -594.81901292 a.u.\n"
        "Imaginary Freq = 1\nC 0.000 0.000 0.000\n"
    )
    first, second = parse_blocks(text)
    assert first["source_label"] == second["source_label"]
    assert first["source_block"] != second["source_block"]
    assert first["page_end"] == 10 and len(first["coordinates"]) == 2
    assert first["source_section"] != second["source_section"]
    assert first["electronic_energy_hartree"] == -555.51498170
    assert "activation_value" not in first
    with pytest.raises(ValueError, match="single imaginary"):
        parse_blocks(text.replace("Imaginary Freq = 1", "Imaginary Freq = 0"))


def test_scheme_source_cannot_supply_a_barrier_or_unbalanced_product():
    source = {
        "product_status": "source_scheme_connectivity_not_optimized_endpoint",
        "ts_imaginary_frequency_count": 1, "ts_electronic_energy_hartree": -516.22221549,
        "tethered_reactant_smiles": "C=C=CC(=O)Nc1ccccc1",
        "product_smiles": "O=C1C=C2CC3C=CC2(C=C3)N1",
    }
    scheme_observation(source)
    with pytest.raises(ValueError, match="barrier"):
        scheme_observation({**source, "activation_value": source["ts_electronic_energy_hartree"]})
    with pytest.raises(ValueError, match="atom-balanced"):
        scheme_observation({**source, "product_smiles": "C1=CCCCC1"})


def test_thermochemistry_cannot_be_promoted_to_a_confirmed_pathway():
    source = {
        "scope_status": "pending_individual_pathway_mechanism_audit", "energy_units": "kcal/mol",
        "raw_source_record": {"coefficients": [-1.0, -1.0, 1.0], "ref": -45.4},
        "reaction_energy_value": -45.4, "ene_smiles": "C=C", "diene_smiles": "C=CC=C",
        "product_smiles": "C1=CCCCC1",
    }
    thermochemistry_observation(source)
    with pytest.raises(ValueError, match="concerted"):
        thermochemistry_observation({**source, "scope_status": "reported_concerted_uncatalyzed"})
    with pytest.raises(ValueError, match="source"):
        thermochemistry_observation({**source, "reaction_energy_value": 45.4})


def test_experimental_failure_does_not_become_a_characterized_product():
    failure = {
        "record_id": "failure", "ene": "A", "diene": "B", "sources": "paper",
        "source_locator": "Table 1", "outcome": "no_reaction", "yield_percent": None,
    }
    validate_curated([failure])
    with pytest.raises(ValueError, match="zero-yield product"):
        validate_curated([{**failure, "yield_percent": 0}])
    with pytest.raises(ValueError, match="zero-yield product"):
        validate_curated([{**failure, "product_smiles": "C1=CCCCC1"}])


def test_material_no_gelation_is_not_zero_conversion_or_a_gel_temperature():
    row = {
        "record_id": "network", "ene": "Bismaleimide", "diene": "Tetrafuran",
        "product": "Reversible DA link population", "sources": "paper",
        "source_locator": "Table 1", "outcome": "network_gelation_not_observed",
        "scan_rate_C_min": 3,
    }
    validate_curated([row])
    for field in ("yield_percent", "conversion_percent", "cooling_gel_temperature_C"):
        with pytest.raises(ValueError, match="No gelation"):
            validate_curated([{**row, field: 0}])
    with pytest.raises(ValueError, match="positive"):
        validate_curated([{**row, "scan_rate_C_min": -3}])


def test_experimental_source_reported_zero_and_trace_remain_distinct(tmp_path):
    zero = {
        "record_id": "exo", "ene": "A", "diene": "B", "sources": "paper",
        "source_locator": "Table 1, exo", "outcome": "product_not_detected",
        "yield_percent": 0, "yield_qualifier": "=",
    }
    trace = {
        **zero, "record_id": "endo", "source_locator": "Table 1, endo",
        "outcome": "trace", "yield_percent": None, "yield_qualifier": "trace",
    }
    validate_curated([zero, trace])
    target = tmp_path / "scope.csv"
    csv_table(target, [zero, trace], ["record_id", "yield_percent", "yield_qualifier"])
    with target.open(encoding="utf-8-sig") as handle:
        exported = list(csv.DictReader(handle))
    assert exported[0]["yield_percent"] == "0"
    assert exported[1]["yield_percent"] == ""
    assert exported[1]["yield_qualifier"] == "trace"


def test_experimental_kinetics_require_units_and_measurement_provenance():
    rate = {
        "record_id": "rate", "ene": "A", "diene": "B", "sources": "paper",
        "source_locator": "Table 2", "outcome": "kinetics_measured",
        "k2_value": 2000, "k2_error": 400, "k2_units": "M^-1 s^-1",
        "kinetic_method": "UV-vis",
    }
    validate_curated([rate])
    for patch in (
        {"k2_units": ""}, {"k2_value": float("nan")},
        {"k2_value": -1}, {"kinetic_method": ""},
        {"k2_error": -1}, {"k2_value": None},
    ):
        with pytest.raises(ValueError, match="Kinetic"):
            validate_curated([{**rate, **patch}])


def mapped_reaction(diene, ene):
    reaction = rdChemReactions.ReactionFromSmarts(
        "[C:1]=[C:2]-[C:3]=[C:4].[C:5]=[C:6]>>[C:1]1-[C:2]=[C:3]-[C:4]-[C:5]-[C:6]-1"
    )
    reactants = [Chem.MolFromSmiles(diene), Chem.MolFromSmiles(ene)]
    mapping = {}
    counter = 1
    for ri, mol in enumerate(reactants):
        Chem.Kekulize(mol, clearAromaticFlags=True)
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(counter)
            mapping[(ri, atom.GetIdx())] = counter
            counter += 1
    product = reaction.RunReactants(reactants)[0][0]
    for atom in product.GetAtoms():
        atom.SetAtomMapNum(
            mapping[(atom.GetIntProp("react_idx"), atom.GetIntProp("react_atom_idx"))]
        )
    Chem.SanitizeMol(product)
    return ".".join(Chem.MolToSmiles(m) for m in reactants) + ">>" + Chem.MolToSmiles(product)


@pytest.mark.parametrize("diene", ["C=CC=C", "C1=CC=CC1", "C1=CC=CO1"])
def test_roles_follow_reactive_path_instead_of_shortest_ring_path(diene):
    reaction = mapped_reaction(diene, "C=CC#N")
    assert da_roles(reaction) == (canonical("C=CC#N"), canonical(diene))
    left, right = reaction.split(">>")
    assert da_roles(".".join(reversed(left.split("."))) + ">>" + right) == da_roles(reaction)


def test_dipolar_cycloaddition_is_not_a_da_reaction():
    with pytest.raises(ValueError):
        da_roles("[CH2:1]=[N+:2]=[N-:3].[CH2:4]=[CH2:5]>>[CH2:1]1[N:2]=[N:3][CH2:4][CH2:5]1")


def test_canonicalization_preserves_stereo_and_charge():
    assert canonical("[CH3:1]/[CH:2]=[CH:3]/[CH3:4]") != canonical("C/C=C\\C")
    assert canonical("[NH4+:3]") == "[NH4+]"


def test_substituent_decoder_does_not_fabricate_stereo():
    assert coded_substrate("4_4", "ene") == "CC=CC"
    assert coded_substrate("6_6_6_6", "diene") == "C=CC=C"
    assert coded_substrate("6_6", "ene") == "C=C"
    assert "@" not in coded_substrate("7_3_2_5", "diene")


def test_retro_inventory_keeps_roles_and_does_not_split_tethers():
    row = retro_candidates("C1=CCCCC1")[0]
    assert row["ene_connectivity"] == "C=C"
    assert row["diene_connectivity"] == "C=CC=C"
    # A second bridge leaves the cut reactant connected.
    rows = retro_candidates("C1=C2CCC(C1)CC2")
    assert any(r["topology"] == "intramolecular" for r in rows)
    for row in rows:
        if row["topology"] == "intramolecular":
            assert "ene_connectivity" not in row


@pytest.mark.parametrize(
    "text,reason",
    [
        ("failed calculation", "normal termination"),
        (
            "Charge = 0 Multiplicity = 3\nNormal termination of Gaussian 16",
            "closed-shell",
        ),
    ],
)
def test_ground_state_inventory_rejects_failed_or_open_shell_logs(text, reason):
    with pytest.raises(ValueError, match=reason):
        gaussian_ground_state(text)


def test_reaction_table_merges_sources_without_averaging_measurements():
    base = {
        "scope_status": "reported_concerted_uncatalyzed",
        "identity_resolution": "source_stereo", "topology": "intermolecular",
        "ene_smiles": "C=C", "diene_smiles": "C=CC=C", "product_smiles": "C1=CCCCC1",
        "source_locator": "input:row=2", "papers": ["paper1"],
    }
    observations = [
        {**base, "dataset": "xtb", "sources": ["paper1", "data1"], "activation_value": 21.7},
        {**base, "dataset": "dft", "sources": ["paper1", "data2"], "activation_value": 35.2},
    ]
    result = aggregate(observations)
    assert len(result) == 1
    assert result[0]["observation_count"] == 2
    assert result[0]["paper_count"] == 1
    assert result[0]["sources"].splitlines() == ["data1", "data2", "paper1"]
    assert [x["activation_value"] for x in observations] == [21.7, 35.2]
    assert observations[0]["reaction_id"] == observations[1]["reaction_id"]


def test_reaction_table_preserves_product_stereo_and_unresolved_paths():
    base = {
        "scope_status": "pending", "identity_resolution": "source_stereo",
        "topology": "intermolecular", "ene_smiles": "C=C",
        "diene_smiles": "C=CC=C", "dataset": "source", "source_locator": "row2",
        "sources": ["paper"],
    }
    observations = [
        {**base, "product_smiles": "C[C@H]1CC=CCC1"},
        {**base, "product_smiles": "C[C@@H]1CC=CCC1"},
        {**base, "product_smiles": "", "pathway": "endo_1"},
        {**base, "product_smiles": "", "pathway": "exo_1"},
    ]
    result = aggregate(observations)
    assert len(result) == 4
    assert len({row["reaction_id"] for row in result}) == 4


@pytest.mark.parametrize("diene", ["C=CC=C", "C1=CC=CC1", "c1ccoc1"])
def test_mixed_database_classifier_accepts_acyclic_and_aromatic_da(diene):
    reaction = mapped_reaction(diene, "C=CC#N")
    result = isolated_da(reaction)
    assert result["ene_smiles"] == canonical("C=CC#N")
    assert result["diene_smiles"] == canonical(diene)
    assert result["topology"] == "intermolecular"
    left, right = reaction.split(">>")
    rows, rejected = classify_batch([(2, {"reaction_id": "r1", "reaction_smiles": right + ">>" + left})])
    assert not rejected
    assert rows[0]["source_direction_for_DA"] == "reverse"


def test_mixed_database_classifier_keeps_intramolecular_substrate_whole():
    row = next(r for r in retro_candidates("C1=C2CCC(C1)CC2") if r["topology"] == "intramolecular")
    result = isolated_da(row["reaction_smiles"])
    assert result["topology"] == "intramolecular"
    assert "ene_smiles" not in result
    assert "." not in result["tethered_reactant_smiles"]


def test_mixed_database_classifier_rejects_spectators():
    reaction = mapped_reaction("C=CC=C", "C=C")
    left, right = reaction.split(">>")
    with pytest.raises(ValueError):
        isolated_da(left + ".[Na+:99]>>" + right + ".[Na+:99]")


def test_mapped_aryne_DA_preserves_and_rejects_ambiguous_kekule_paths():
    reaction = (
        "[c:1]1([CH3:7])[n:2][n:9][c:13]([CH3:11])[n:6][n:3]1."
        "[c:4]1[cH:5][cH:10][cH:8][cH:14][c:12]#1>>"
        "[C:1]12([CH3:7])[N:2]=[N:9][C:13]([CH3:11])"
        "([c:4]3[cH:5][cH:10][cH:8][cH:14][c:12]31)[N:6]=[N:3]2"
    )
    # Either three-bond route around the tetrazine ring satisfies the observed
    # endpoint edits. Atom-map ordering must not arbitrarily select one route.
    with pytest.raises(ValueError, match="no_unique_six_center_4plus2"):
        isolated_da(reaction)
    left, right = reaction.split(">>")
    for permutation in (range(14, 0, -1), range(2, 16)):
        pair = [Chem.MolFromSmiles(left), Chem.MolFromSmiles(right)]
        mapping = dict(zip(range(1, 15), permutation, strict=True))
        for mol in pair:
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(mapping[atom.GetAtomMapNum()])
        with pytest.raises(ValueError, match="no_unique_six_center_4plus2"):
            isolated_da(
                Chem.MolToSmiles(pair[0]) + ">>" + Chem.MolToSmiles(pair[1])
            )
    product = Chem.MolFromSmiles(reaction.split(">>")[1])
    forms = resonance_forms(product, max_structures=32, aromatic_only=True)
    assert len({tuple(b.GetBondTypeAsDouble() for b in m.GetBonds()) for m in forms}) > 1
    with pytest.raises(ValueError, match="enumeration_limit"):
        resonance_forms(product, max_structures=2)


def test_mapped_benzene_DA_retains_unresolved_alternative_six_centers():
    with pytest.raises(ValueError, match="no_unique_six_center_4plus2"):
        isolated_da(mapped_reaction("c1ccccc1", "C=CC#N"))


def test_ambiguous_reaction_qm_centers_require_explicit_pending_audit():
    assert reaction_qm_scope({}) == "reported_concerted_uncatalyzed"
    pending = {"classification_status": "pending_ambiguous_resonance_centers"}
    with pytest.raises(ValueError, match="audit locator"):
        reaction_qm_scope(pending)
    assert reaction_qm_scope({**pending, "classification_audit": "audit.json:record=1"}) == (
        "pending_ambiguous_resonance_centers"
    )
    with pytest.raises(ValueError, match="Unsupported"):
        reaction_qm_scope({"classification_status": "unreviewed"})


def test_material_kinetic_fits_preserve_experiment_and_temperature_joins():
    parent = {"record_id": "condition1", "ene": "ene", "diene": "diene",
              "product": "ensemble", "sources": "paper", "temperature_C": 40}
    second = {**parent, "record_id": "condition2", "temperature_C": 50}
    group = {**{k: parent[k] for k in ("ene", "diene", "product", "sources")},
             "fit_id": "arr1", "method": "FTIR", "solvent": "bulk", "kinetic_order": 2,
             "temperatures_C": [40, 50], "activation_energy_kJ_mol": 40,
             "preexponential_value": 1e4, "preexponential_units": "L mol^-1 min^-1",
             "fit_r2": 0.98, "source_locator": "Table 1"}
    first = {**parent, "fit_id": "k1", "experiment_record_id": "condition1",
             "arrhenius_fit_id": "arr1", "method": "FTIR", "solvent": "bulk",
             "kinetic_order": 2, "apparent_rate_value": 0.001,
             "apparent_rate_units": "L mol^-1 min^-1", "fit_r2": 0.99,
             "source_locator": "Table 1"}
    other = {**first, "fit_id": "k2", "experiment_record_id": "condition2", "temperature_C": 50}
    validate_fits([parent, second], [first, other], [group])
    for patch in ({"experiment_record_id": "missing"}, {"temperature_C": 60},
                  {"apparent_rate_units": ""}, {"fit_r2": float("nan")}):
        with pytest.raises(ValueError):
            validate_fits([parent, second], [{**first, **patch}, other], [group])
    with pytest.raises(ValueError, match="temperatures"):
        validate_fits([parent, second], [first, other], [{**group, "temperatures_C": [40, 80]}])
    with pytest.raises(ValueError, match="Duplicate"):
        validate_fits([parent, second], [first, first], [group])


def test_experimental_tethered_graphs_remain_whole_and_balanced():
    row = {
        "record_id": "tethered", "ene": "MCP site", "diene": "Furan site",
        "sources": "source", "source_locator": "source scheme", "topology": "intramolecular",
        "tethered_reactant_smiles": "Cc1ccc(S(=O)(=O)N(CC(c2ccccc2)=C2CC2)Cc2ccco2)cc1",
        "product_smiles": "Cc1ccc(S(=O)(=O)N2CC3(c4ccccc4)C4(CC4)C4C=CC3(C2)O4)cc1",
    }
    validate_curated([row])
    for patch in ({"ene_smiles": "C=C"}, {"topology": "intermolecular"},
                  {"product_smiles": "C1=CCCCC1"},
                  {"tethered_reactant_smiles": "C=C.C=CC=C"}):
        with pytest.raises(ValueError):
            validate_curated([{**row, **patch}])


def test_reported_pathway_barriers_do_not_silently_change_conformer_reference():
    reactant = canonical('Cc1ccc(S(=O)(=O)N(CC(c2ccccc2)=C2CC2)Cc2ccco2)cc1')
    product = canonical('Cc1ccc(S(=O)(=O)N2CC3(c4ccccc4)C4(CC4)C4C=CC3(C2)O4)cc1')
    row = {'scope_status':'reported_concerted_uncatalyzed', 'topology':'intramolecular',
           'source_graph_match':[{'topology':'intramolecular'}],
           'tethered_reactant_smiles':reactant, 'product_smiles':product,
           'activation_value':12.4, 'reaction_energy_value':-16.8, 'energy_units':'kcal/mol',
           'raw_source_record':{'reported_dG_dagger':12.4, 'reported_dG_rxn':-16.8},
           'raw_coordinate_endpoints':{
               'reactant':{'graph':{'smiles':reactant}, 'lowest_frequency_cm_1':17.1, 'free_energy_hartree':-100.0},
               'product':{'graph':{'smiles':product}, 'lowest_frequency_cm_1':24.2, 'free_energy_hartree':-100.1},
           }}
    assert coordinate_pathway_observation(row)['reaction_energy_value'] == -16.8
    for patch in ({'reaction_energy_value':-62.75}, {'energy_units':'Hartree'}, {'ene_smiles':'C=C'}):
        with pytest.raises(ValueError):
            coordinate_pathway_observation({**row, **patch})


def test_complex_pathway_preserves_reference_and_native_product_evidence():
    row = {
        'topology': 'intermolecular', 'ene_smiles': 'C=C', 'diene_smiles': 'C=CC=C',
        'product_smiles': 'C1=CCCCC1', 'scope_status': 'reported_concerted_uncatalyzed',
        'activation_value': 8.9, 'reaction_energy_value': None, 'energy_units': 'kcal/mol',
        'energy_reference_kind': 'reported_G_relative_to_pre_reaction_complex',
        'raw_source_record': {'reported_dG_dagger': 8.9, 'reported_dG_rxn': None,
                              'energy_reference_kind': 'reported_G_relative_to_pre_reaction_complex'},
        'raw_coordinate_reactant': {'coordinate_graph': {'smiles': 'C=CC=C.C=C'}},
        'raw_coordinate_product': {'coordinate_graph': {'smiles': 'C1=CCCCC1'}},
        'source_graph_match': [{'topology': 'intermolecular', 'ene_connectivity': 'C=C',
                                'diene_connectivity': 'C=CC=C'}],
        'mechanism_review': {'evidence': 'source_reported_single_step_DA_model',
                             'source_locator': 'source Figure 3', 'source_sha256': 'source-binding'},
    }
    assert intermolecular_pathway_observation(row)['reaction_energy_value'] is None
    for patch in ({'energy_reference_kind': 'separated_reactants'},
                  {'activation_value': 12.0}, {'energy_units': 'kJ/mol'},
                  {'mechanism_review': {}}, {'product_smiles': 'C1=CCCC1'},
                  {'ene_smiles': 'CC'}, {'product_smiles': ''},
                  {'ene_smiles': 'C=CC=C', 'diene_smiles': 'C=C'}):
        with pytest.raises(ValueError):
            intermolecular_pathway_observation({**row, **patch})
    pending = {**row, 'scope_status': 'pending_native_product_geometry',
               'product_smiles': '', 'raw_coordinate_product': None, 'source_graph_match': []}
    assert intermolecular_pathway_observation(pending)['product_smiles'] == ''
    with pytest.raises(ValueError):
        intermolecular_pathway_observation({**pending, 'raw_coordinate_product': row['raw_coordinate_product']})


def test_native_ts_scheme_join_does_not_promote_missing_modes_or_composite_energies():
    atoms = [[6, 0, 0, 0] for _ in range(6)] + [[1, 0, 0, 0] for _ in range(10)]
    row = {
        'scope_status': 'pending_native_TS_and_source_product_pathway_audit',
        'topology': 'intermolecular', 'ene_smiles': 'C=C', 'diene_smiles': 'C=CC=C',
        'product_smiles': 'C1=CCCCC1',
        'product_status': 'source_scheme_connectivity_not_optimized_endpoint',
        'raw_native_TS': {'role': 'TS', 'raw_atomic_numbers_and_coordinates': atoms,
                           'energy_0K_hartree': -100.0},
        'raw_source_scheme': {'ene_smiles': 'C=C', 'diene_smiles': 'C=CC=C',
                              'product_smiles': 'C1=CCCCC1'},
        'source_scope_review': {'source_locator': 'native TS section', 'source_sha256': 'source'},
        'source_graph_match': [{'topology': 'intermolecular'}],
    }
    assert native_ts_scheme_observation(row)['scope_status'].startswith('pending')
    for patch in ({'scope_status': 'reported_concerted_uncatalyzed'},
                  {'activation_value': -100.0}, {'ts_electronic_energy_hartree': -100.0},
                  {'ts_imaginary_frequency_count': 1}, {'product_smiles': 'C1=CCCC1'},
                  {'raw_native_TS': {**row['raw_native_TS'], 'scope_status': 'excluded_catalytic_AlCl3'}},
                  {'raw_native_TS': {**row['raw_native_TS'], 'raw_atomic_numbers_and_coordinates': atoms+[[13, 0, 0, 0]]}}):
        with pytest.raises(ValueError):
            native_ts_scheme_observation({**row, **patch})
    missing = {**row, 'product_smiles': '', 'raw_source_scheme': None, 'source_graph_match': []}
    assert native_ts_scheme_observation(missing)['product_smiles'] == ''


def test_experimental_hydrated_endpoints_require_explicit_balanced_water():
    row = {
        "record_id": "furfural_hydrate", "ene": "N-methylmaleimide", "diene": "furfural",
        "sources": "source", "source_locator": "source Table 1",
        "ene_smiles": "CN1C(=O)C=CC1=O", "diene_smiles": "O=Cc1ccco1",
        "product_smiles": "CN1C(=O)C2C3C=CC(C(O)O)(O3)C2C1=O",
        "incorporated_water_equivalents": 1,
    }
    validate_curated([row])
    for patch in ({"incorporated_water_equivalents": 0},
                  {"incorporated_water_equivalents": True},
                  {"incorporated_water_equivalents": -1}, {"diene_smiles": ""},
                  {"product_smiles": "CN1C(=O)C2C3C=CC(C=O)(O3)C2C1=O"}):
        with pytest.raises(ValueError):
            validate_curated([{**row, **patch}])


def test_reverse_da_energy_conversion_preserves_transition_state_reference():
    raw = {"dE": "20", "dE_dagger": "30", "dH": "18", "dH_dagger": "29",
           "dG": "12", "dG_dagger": "25"}
    result = addition_energies(raw, "reverse")
    assert result == {
        "dE": -20, "dE_dagger": 10, "dH": -18, "dH_dagger": 11,
        "dG": -12, "dG_dagger": 13,
    }
    assert addition_energies(raw, "forward")["dG_dagger"] == 25
