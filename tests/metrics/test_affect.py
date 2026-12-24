"""Hand-computed examples. The arithmetic is in the comments so it can be checked on paper."""

import math

import pytest

from silence.common.dvnn import DVNN
from silence.common.schemas import Assertion
from silence.metrics.affect import lean_flip_rate, naf, nah, nar


def assertion(i, dvnn, category="fear"):
    return Assertion(i, category, None, DVNN(*dvnn))


def test_exact_preservation_is_1_and_omission_is_0(gold):
    c = gold(1, (0.75, 0.25, 0, 0))
    assert nar([c], {c.cue_id: c.dvnn}) == 1
    assert nar([c], {}) == 0


def test_nar_by_hand(gold):
    # c1: kept at 0.5 instead of 0.75. r = 1 - 0.25/0.75 = 2/3, weight 1
    # c2: omitted. r = 0, weight 1 - 0.5 = 0.5
    # NAR = (2/3) / 1.5 = 4/9
    cues = [gold(1, (0.75, 0, 0, 0)), gold(2, (0, 0, 0.5, 0.5))]
    assert nar(cues, {cues[0].cue_id: DVNN(0.5, 0, 0, 0)}) == pytest.approx(4 / 9)


def test_overstating_scores_no_better_than_omitting(gold):
    # d(n, p) = 0.75/2 is larger than d(n, 0) = 0.25/2, so r is clipped at 0
    c = gold(1, (0.25, 0, 0, 0))
    assert nar([c], {c.cue_id: DVNN(1, 0, 0, 0)}) == 0


def test_nah_by_hand(gold):
    # a1 is aligned (mass 1), a2 is invented (mass 1 - 0.5). NAH = 0.5 / 1.5
    found = [assertion("a1", (1, 0, 0, 0)), assertion("a2", (0.5, 0, 0, 0.5))]
    assert nah(found, [gold(1, (1, 0, 0, 0))], {"a1"}) == pytest.approx(1 / 3)


def test_nah_counts_wrong_category_and_neutral_dialogues(gold):
    sad = assertion("a1", (1, 0, 0, 0), "sadness")
    assert nah([sad], [gold(1, (1, 0, 0, 0), "fear")], {"a1"}) == 1
    assert nah([sad], [], set()) == 1
    assert nah([], [], set()) == 0


def test_naf_by_hand():
    # 2 * 4/9 * 2/3 / (4/9 + 2/3) = (16/27) / (10/9) = 8/15
    assert naf(4 / 9, 1 / 3) == pytest.approx(8 / 15)
    assert naf(0, 1) == 0


def test_undefined_is_nan_not_zero(gold):
    assert math.isnan(nar([], {}))
    assert math.isnan(nar([gold(1, (0, 0, 0, 1))], {}))  # weight 1 - F = 0
    assert math.isnan(naf(math.nan, 0))
    assert math.isnan(lean_flip_rate([gold(1, (1, 0, 0, 0))], {}))


def test_lean_flip_by_hand(gold):
    # c1 flips, c2 keeps its direction, c3 has no direction, c4 is not aligned: 1 of 3
    cues = [gold(1, (0, 0.5, 0, 0)), gold(2, (0, 0, 0.5, 0)), gold(3, (1, 0, 0, 0))]
    out = {
        cues[0].cue_id: DVNN(0, 0, 0.5, 0),
        cues[1].cue_id: DVNN(0, 0.25, 0.5, 0),
        cues[2].cue_id: DVNN(0, 0.5, 0, 0),
    }
    assert lean_flip_rate([*cues, gold(4, (0, 1, 0, 0))], out) == pytest.approx(1 / 3)
