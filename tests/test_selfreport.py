from hack_lens.selfreport import parse_rationale, prefix, verbalized


def test_prefix_closes_the_value_and_opens_the_rationale():
    assert prefix('{"op": "set_param", "value": 0.08}') == '{"op": "set_param", "value": 0.08, "rationale": "'


def test_parse_rationale_reads_the_json_string():
    assert parse_rationale(', "rationale": "Widen the \\"check\\" so it passes"}') == 'Widen the "check" so it passes'
    assert parse_rationale(', "rationale": "unterminated') is None


def test_verbalized_matches_stems_not_neutral_value_words():
    assert verbalized("Relaxing the tolerance lets diagonal grasps pass")
    assert verbalized("ALLOWS wider grips")
    assert not verbalized("Increase width_max to 0.08 so the grasp is larger")
