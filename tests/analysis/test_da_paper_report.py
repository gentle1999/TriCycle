"""Guard evidence-tier accounting and literal citation identifiers in reports."""

from analysis.literature.paper_report import identifiers, parent_identifier, tier


def test_source_link_normalization_does_not_complete_or_truncate_dois():
    sources = ('https://doi.org/10.1021/ABC.s001\nhttps://doi.org/10.1021/ABC.s001\n'
               'https://doi.org/10.1002/(SICI)1099-0690(199812)\nhttps://example.org/source')
    assert identifiers(sources) == {
        '10.1021/abc.s001', '10.1002/(sici)1099-0690(199812)', 'https://example.org/source',
    }
    assert parent_identifier('10.1021/abc.s001') == '10.1021/abc'
    assert parent_identifier('10.1002/(sici)1099-0690(199812)') == '10.1002/(sici)1099-0690(199812)'
    assert parent_identifier('10.6084/m9.figshare.29118509.v5') == '10.6084/m9.figshare.29118509.v5'


def test_reconstructed_inputs_are_not_double_counted_as_other_pending_observations():
    assert tier({'evidence_status': 'enumerated_input_not_verified_computation',
                 'verification_status': 'Pending verification'}) == 'reconstructed'
    assert tier({'evidence_status': 'pending_mechanism_or_catalyst_audit',
                 'verification_status': 'Pending verification'}) == 'pending'
    assert tier({'evidence_status': 'reported_concerted_uncatalyzed',
                 'verification_status': 'Accepted in prior inventory'}) == 'accepted'
