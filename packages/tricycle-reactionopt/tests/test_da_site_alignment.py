"""DA site-policy, graph conservation, and stereospecific enumeration regressions."""

import json

import pytest
from rdkit import Chem
from rdkit.Chem import rdChemReactions
from tricycle_core import ExecutionContext
from tricycle_core.errors import InvalidRequestError
from tricycle_reactionopt import (
    DielsAlderEnumerationRequest as Request,
)
from tricycle_reactionopt import (
    DielsAlderSubstratePair as Pair,
)
from tricycle_reactionopt import (
    Reaction,
    ReactionOptPlugin,
)
from tricycle_reactionopt import (
    enumerate_diels_alder_reactions as enumerate_da,
)
from tricycle_reactionopt.screening_rules import ScreeningRules, SubstrateScreener


def run(ene, diene, **kwargs):
    return enumerate_da(Request((Pair(ene_smiles=ene, diene_smiles=diene),), **kwargs))


def identities(result, stereo=True):
    values = set()
    for row in result.candidates:
        mol = Chem.MolFromSmiles(row["product_smiles"])
        if not stereo:
            Chem.RemoveStereochemistry(mol)
        values.add(Chem.MolToSmiles(mol))
    return values


def explicit(text):
    settings = Chem.SmilesParserParams()
    settings.removeHs = False
    return Chem.MolFromSmiles(text, settings)


def assert_conserved(row):
    left, right = map(explicit, row["mapped_reaction_smiles"].split(">>"))
    assert left is not None and right is not None

    def atom_signature(m):
        return sorted(
            (a.GetAtomMapNum(), a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge())
            for a in m.GetAtoms()
        )

    assert atom_signature(left) == atom_signature(right)
    assert len({a.GetAtomMapNum() for a in right.GetAtoms()}) == right.GetNumAtoms()
    assert all(a.GetAtomMapNum() > 0 for a in right.GetAtoms())

    def bonds(m):
        return {
            tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum())))
            for b in m.GetBonds()
        }

    assert not bonds(left) - bonds(right)
    assert len(bonds(right) - bonds(left)) == 2
    Reaction.from_rxn_smiles(row["mapped_reaction_smiles"])


@pytest.mark.parametrize(
    ("ene", "diene", "count"),
    [
        ("C#C", "C=CC=C", 1),
        ("C=N", "C=CC=C", 1),
        ("N=N", "C=CC=C", 1),
        ("C=CC#N", "C=C(C)C=C", 4),
        ("C=C", "C1C=CC=C1", 1),
        ("C=C", "c1ccoc1", 1),
        ("C=C", "[O-][n+]1cccnc1", 2),
        ("C=C=C", "C=CC=C", 1),
        ("C=C.C=C", "C=CC=C", 1),
        ("C=C.[NH4+].[Cl-]", "C=CC=C", 1),
        ("C=C", "C=CC=CC(F)(F)F", 2),
    ],
)
def test_extended_centers_rings_spectators_and_nitriles(ene, diene, count):
    result = run(ene, diene)
    assert result.complete and len(result.candidates) == count
    audit = result.pair_audits[0]
    assert audit["pathways_expected"] == audit["pathways_visited"]
    assert audit["pathways_expected"] == 2 * audit["ene_raw_sites"] * audit["diene_raw_sites"]
    assert all(
        p["complete"] and p["stereo_assignments_expected"] == p["stereo_assignments_visited"]
        for p in audit["pathways"]
    )
    for row in result.candidates:
        assert_conserved(row)
    if ene == "C#C":
        assert identities(result) == {"C1=CCC=CC1"}
    if ene == "C=CC#N":
        assert len(identities(result, stereo=False)) == 2
        assert all(
            Chem.MolFromSmiles(r["product_smiles"]).HasSubstructMatch(Chem.MolFromSmarts("C#N"))
            for r in result.candidates
        )
    if ene in ("C=C=C", "C=C.C=C"):
        assert audit["ene_raw_sites"] == 2  # Equivalent paths are visited, not discarded.


@pytest.mark.parametrize(
    ("ene", "diene"),
    [
        ("c1ccccc1", "C=CC=C"),
        ("C=C", "C=Cc1ccccc1"),
        ("C=C", "C=C1C=COC1"),
        ("C#N", "C=CC=C"),
        ("C=O", "C=CC=C"),
        ("C=S", "C=CC=C"),
        ("C=C", "c1nncnn1"),
        ("C=CC=C", "C=CC=C"),
        ("C=CCC(Cl)=C", "C=CC=C"),
    ],
)
def test_rejected_or_wrong_role_sites_do_not_generate_products(ene, diene):
    with pytest.raises(InvalidRequestError, match="site classes"):
        run(ene, diene)


@pytest.mark.parametrize(
    ("first", "second", "role", "first_count", "second_count"),
    [
        ("C/C=C/C", "C/C=C\\C", "ene", 2, 1),
        ("C/C=C/C=C/C", "C/C=C/C=C\\C", "diene", 1, 2),
        ("C1CCC/C=C/CC1", "C1CCC/C=C\\CC1", "ene", 2, 1),
    ],
)
def test_suprafacial_transfer_distinguishes_EZ_and_does_not_force_macrocycle_cis(
    first, second, role, first_count, second_count
):
    def pair(value):
        return (value, "C=CC=C") if role == "ene" else ("C=C", value)

    a, b = run(*pair(first)), run(*pair(second))
    assert len(a.candidates) == first_count and len(b.candidates) == second_count
    assert identities(a).isdisjoint(identities(b))
    assert identities(a) | identities(b) == identities(run(*pair(first), stereochemistry="all"))


def test_remote_stereo_and_atom_order_are_preserved():
    e, d = "C[C@H](F)C=C", "C/C=C/C=C/C"
    expected = run(e, d)
    mirror = run(e.replace("@", "@@"), d)
    assert identities(expected).isdisjoint(identities(mirror))
    for index in range(6):
        changed = []
        for smi in (e, d):
            mol = Chem.MolFromSmiles(smi)
            order = list(range(mol.GetNumAtoms()))
            order = order[index % len(order) :] + order[: index % len(order)]
            changed.append(Chem.MolToSmiles(Chem.RenumberAtoms(mol, order), canonical=False))
        assert identities(run(*changed)) == identities(expected)


@pytest.mark.parametrize(
    ("ene", "diene", "connectivity_count", "stereo_count"),
    [
        ("O=C1OC(=O)C=C1", "C1C=CC=C1", 1, 2),  # Endo/exo primary adducts.
        ("C/C=C/C", "C=CC=C", 1, 2),  # A trans enantiomer pair.
        ("C/C=C/CC", "C(C)=CC=C", 2, 8),  # Two regioisomers, four stereo forms each.
    ],
)
def test_stereoisomers_are_not_collapsed_to_connectivities(
    ene, diene, connectivity_count, stereo_count
):
    result = run(ene, diene)
    assert result.complete
    assert len(identities(result, stereo=False)) == connectivity_count
    assert len(identities(result)) == stereo_count
    products_by_connectivity = {}
    for row in result.candidates:
        molecule = Chem.MolFromSmiles(row["product_smiles"])
        stereo = Chem.MolToSmiles(molecule)
        Chem.RemoveStereochemistry(molecule)
        products_by_connectivity.setdefault(Chem.MolToSmiles(molecule), set()).add(stereo)
    assert {len(group) for group in products_by_connectivity.values()} == {
        stereo_count // connectivity_count
    }
    for path in result.pair_audits[0]["pathways"]:
        assert path["stereo_assignments_visited"] == path["stereo_assignments_expected"]


def test_limits_report_incomplete_and_do_not_randomly_claim_exhaustiveness():
    full = run("C=CC#N", "C=C(C)C=C")
    limited = run("C=CC#N", "C=C(C)C=C", max_products_per_pair=1)
    assert not limited.complete and len(identities(limited)) < len(identities(full))
    stereo = run("C/C=C/C", "C/C=C/C=C/C", max_isomers_per_product=1)
    assert not stereo.complete
    assert all(not row["enumeration_complete"] for row in stereo.candidates)
    assert any(not p["complete"] for p in stereo.pair_audits[0]["pathways"])


@pytest.mark.parametrize(
    ("ene", "diene"),
    [
        ("CC#C", "C=C(C)C=C"),
        ("C=CC#N", "C=C(C)C=C"),
        ("C=C", "[O-][n+]1cccnc1"),
        ("C=C", "C1C=CC=C1"),
        ("C=N", "C=CN=N"),
    ],
)
def test_independent_RDKit_reaction_template_covers_all_accepted_regioconnectivities(ene, diene):
    screener = SubstrateScreener(ScreeningRules())
    reactants = []
    sites = []
    for smi, role in ((ene, "ene"), (diene, "diene")):
        mol = Chem.MolFromSmiles(Chem.MolToSmiles(Chem.MolFromSmiles(smi)))
        site = screener.reactive_sites(mol)
        sites.append({min(path, path[::-1]) for path in getattr(site, role)})
        Chem.Kekulize(mol, clearAromaticFlags=True)
        reactants.append(mol)
    expected = set()
    for old, new in [("=", "-"), ("#", "=")]:
        template = rdChemReactions.ReactionFromSmarts(
            f"[#6,#7:1]{old}[#6,#7:2].[#6,#7:3]=[#6,#7:4]-[#6,#7:5]=[#6,#7:6]"
            f">>[#6,#7:1]1{new}[#6,#7:2]-[#6,#7:3]-[#6,#7:4]=[#6,#7:5]-[#6,#7:6]1"
        )
        for (product,) in template.RunReactants(tuple(reactants), maxProducts=0):
            atoms = {
                a.GetIntProp("old_mapno"): a.GetIntProp("react_atom_idx")
                for a in product.GetAtoms()
                if a.HasProp("old_mapno")
            }
            ep = tuple(atoms[i] for i in (1, 2))
            dp = tuple(atoms[i] for i in (3, 4, 5, 6))
            if min(ep, ep[::-1]) not in sites[0] or min(dp, dp[::-1]) not in sites[1]:
                continue
            Chem.SanitizeMol(product)
            Chem.RemoveStereochemistry(product)
            expected.add(Chem.MolToSmiles(product))
    assert expected == identities(run(ene, diene), stereo=False)


def test_plugin_exports_pathway_evidence(tmp_path):
    request = Request(
        (Pair(ene_smiles="C#C", diene_smiles="C=CC=C"),), output_csv=str(tmp_path / "reactions.csv")
    )
    result = ReactionOptPlugin().execute_diels_alder_enumeration(
        request, ExecutionContext(run_id="alkyne-audit", workdir=tmp_path, dry_run=False)
    )
    evidence = json.loads((tmp_path / "reactions.audit.json").read_text())
    assert evidence["schema_version"].endswith("v2") and evidence["complete"]
    assert evidence["pair_audits"][0]["pathways_visited"] == 2
    assert len(result.outputs) == 2
