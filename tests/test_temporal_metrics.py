import pytest

from omnicapbench_eval.mtss_metrics import range_to_union_iou, temporal_iou, valid_range


@pytest.mark.parametrize("value", ["NaN", "inf", "-inf", 10**400])
def test_invalid_endpoint_does_not_corrupt_temporal_scores(value):
    valid = [1, 3]
    for invalid in ([value, 3], [1, value]):
        assert valid_range(invalid) is None
        assert temporal_iou(invalid, valid) == 0
        assert range_to_union_iou(valid, [valid, invalid]) == pytest.approx(1.0)


def test_numeric_strings_and_zero_duration_are_supported():
    assert valid_range(["2.5", 2.5]) == [2.5, 2.5]
    assert temporal_iou([1, 4], ["2", "5"]) == pytest.approx(0.5)
