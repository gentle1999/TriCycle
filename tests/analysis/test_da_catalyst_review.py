"""Keep catalyst eligibility independent of completeness and generated inputs."""

import pytest
from rdkit import Chem

from analysis.literature.catalyst_review import eligibility, validate_lording_model


def test_missing_catalyst_evidence_is_not_an_inclusion_decision():
    assert eligibility('catalyst_status_unresolved') == 'catalyst_confirmation_pending'
    assert eligibility('catalytic') == 'exclude_catalytic'
    with pytest.raises(ValueError):
        eligibility('no_keyword_found')


def test_generated_inputs_are_not_promoted_to_completed_data():
    assert eligibility('input_only_no_catalyst_modeled') == 'candidate_input_only'
    assert eligibility('no_catalyst_modeled') == 'include_data'
    assert eligibility('no_added_catalyst_reported') == 'include_data'


def test_paper_level_decision_cannot_admit_a_catalyst_containing_native_model():
    numbers = [atom.GetAtomicNum() for atom in Chem.AddHs(Chem.MolFromSmiles('C=C.C=CC=C')).GetAtoms()]
    model = {'ene_smiles': 'C=C', 'diene_smiles': 'C=CC=C',
             'raw_native_TS': {'raw_atomic_numbers_and_coordinates': [[n, 0, 0, 0] for n in numbers]}}
    validate_lording_model(model)
    model['raw_native_TS']['raw_atomic_numbers_and_coordinates'] += [[13, 0, 0, 0], *[[17, 0, 0, 0]] * 3]
    with pytest.raises(ValueError):
        validate_lording_model(model)
