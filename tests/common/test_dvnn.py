import pytest

from silence.common.dvnn import DVNN, ZERO, broumi_score, dvnn_distance, i_bar


def test_distance_by_hand():
    # differences 0.25, 0.25, 0.25, 0.25 -> sqrt(4 * 0.0625) / 2 = 0.5 / 2
    assert dvnn_distance(DVNN(0.75, 0.5, 0.25, 0.25), DVNN(0.5, 0.25, 0, 0)) == 0.25
    assert dvnn_distance(ZERO, DVNN(1, 1, 1, 1)) == 1


def test_score_by_hand():
    # (2 + 0.75 - 0.25 - 0) / 3
    assert broumi_score(DVNN(0.75, 0.25, 0, 0)) == pytest.approx(2.5 / 3)
    # i_bar is capped at 1: (2 + 0.5 - 1 - 0) / 3
    assert i_bar(DVNN(0.5, 0.75, 0.75, 0)) == 1
    assert broumi_score(DVNN(0.5, 0.75, 0.75, 0)) == 0.5


def test_raw_ratings_and_json():
    d = DVNN.from_raw(3, 0, 1, 0)
    assert d.to_dict() == {"T": 0.75, "I_T": 0.0, "I_F": 0.25, "F": 0.0}
    assert DVNN.from_dict(d.to_dict()) == d


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan")])
def test_out_of_range_is_rejected(bad):
    with pytest.raises(ValueError):
        DVNN(bad, 0, 0, 0)
