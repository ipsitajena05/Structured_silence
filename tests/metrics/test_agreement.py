import math

import pytest

from silence.metrics.agreement import agreement_report, fleiss_kappa, match_cues, span_f1


def test_span_f1_by_hand(raw):
    a = [raw("a1", 0, 10), raw("a1", 20, 30)]
    b = [raw("a2", 0, 10), raw("a2", 25, 40), raw("a2", 50, 60)]
    assert span_f1(a, b, exact=True) == pytest.approx(2 * 1 / 5)
    assert span_f1(a, b) == pytest.approx(2 * 2 / 5)
    assert math.isnan(span_f1([], []))


def test_one_long_span_matches_only_one_short_span(raw):
    assert span_f1([raw("a1", 0, 30)], [raw("a2", 0, 20), raw("a2", 21, 30)]) == pytest.approx(
        2 / 3
    )


def test_same_offsets_in_other_turn_do_not_match(raw):
    assert span_f1([raw("a1", 0, 5)], [raw("a2", 0, 5, turn=2)]) == 0


def test_matching_prefers_best_overlap(raw):
    units = match_cues([raw("a1", 0, 10), raw("a2", 8, 20), raw("a2", 0, 9), raw("a3", 1, 10)])
    assert sorted(len(u) for u in units) == [1, 3]
    assert next(u for u in units if len(u) == 3)["a2"].span_start == 0


def test_fleiss_kappa_by_hand():
    # three raters, two items: AAA (P = 1) and AAB (P = 1/3). Mean P = 2/3
    # shares A = 5/6, B = 1/6, so Pe = 26/36. kappa = (24 - 26) / (36 - 26) = -0.2
    assert fleiss_kappa([["A"] * 3, ["A", "A", "B"]]) == pytest.approx(-0.2)
    assert fleiss_kappa([["A"] * 3, ["B"] * 3]) == 1
    assert math.isnan(fleiss_kappa([["A"] * 3]))


def test_report(raw):
    who = ["a1", "a2", "a3"]
    cues = []
    for a in who:
        cues.append(raw(a, 0, 5, (4, 0, 0, 0), "fear"))
        cues.append(raw(a, 10, 15, (1, 3, 0, 0), "sadness"))
        cues.append(raw(a, 20, 25, (0, 0, 2, 1), "sadness"))
    r = agreement_report([*cues, raw("a1", 40, 45)], who)
    assert (r["n_units_all"], r["n_units_two_or_more"], r["n_units_hedged"]) == (3, 3, 2)
    assert r["category_kappa"] == r["direction_kappa"] == 1
    assert r["degree_alpha"] == {"T": 1, "I_T": 1, "I_F": 1, "F": 1}
    # a1-a2: 2*3/7, a1-a3: 2*3/7, a2-a3: 1
    assert r["span_f1_mean"]["partial"] == pytest.approx((6 / 7 + 6 / 7 + 1) / 3)


def test_hedge_threshold_is_inclusive(raw):
    # I_T + I_F = 0.25, 0.25, 0.5 -> mean 1/3; and 0.25 everywhere -> below 0.3
    who = ["a1", "a2", "a3"]
    cues = [raw(a, 0, 5, (1, i, 0, 0)) for a, i in zip(who, (1, 1, 2), strict=True)]
    cues += [raw(a, 10, 15, (1, 1, 0, 0)) for a in who]
    assert agreement_report(cues, who)["n_units_hedged"] == 1
