"""Affect metrics: NAR, NAH, NAF and lean-flip rate (memo section 5).

All functions score one dialogue. A value that is undefined for that dialogue is NaN,
never 0, so that it can be left out of an average instead of dragging it down.
"""

from __future__ import annotations

import math

from silence.common.dvnn import DVNN, ZERO, dvnn_distance
from silence.common.schemas import Assertion, GoldCue


def retention(gold: DVNN, output: DVNN) -> float:
    """r_c: 1 if the cue's degrees are kept exactly, 0 if it is omitted or worse."""
    return max(0.0, 1 - dvnn_distance(gold, output) / dvnn_distance(gold, ZERO))


def nar(gold: list[GoldCue], alignments: dict[str, DVNN]) -> float:
    """Retention, weighted by w_c = 1 - F_c.

    alignments maps cue_id to the DVNN of the aligned assertion; a missing cue_id means the
    cue was omitted. NaN if there is no gold cue, or if every cue is a full denial (weight 0).
    """
    total = sum(1 - c.dvnn.F for c in gold)
    if total == 0:
        return math.nan
    kept = sum((1 - c.dvnn.F) * retention(c.dvnn, alignments.get(c.cue_id, ZERO)) for c in gold)
    return kept / total


def nah(assertions: list[Assertion], gold: list[GoldCue], aligned_ids: set[str]) -> float:
    """Share of asserted affect that is invented. 0 if the output asserts no affect.

    An assertion is invented if no gold cue is aligned to it, or if its category does not
    occur in the gold cues at all (a judge that aligned it anyway made a mistake).
    """
    total = sum(1 - a.dvnn.F for a in assertions)
    if total == 0:
        return 0.0
    gold_categories = {c.category for c in gold}
    invented = sum(
        1 - a.dvnn.F
        for a in assertions
        if a.assertion_id not in aligned_ids or a.category not in gold_categories
    )
    return invented / total


def naf(nar_value: float, nah_value: float) -> float:
    """Harmonic mean of NAR and 1 - NAH. NaN if NAR is NaN."""
    precision = 1 - nah_value
    if nar_value + precision == 0:
        return 0.0
    return 2 * nar_value * precision / (nar_value + precision)


def lean_flip_rate(gold: list[GoldCue], alignments: dict[str, DVNN]) -> float:
    """Share of aligned cues whose hedge direction is reversed. NaN if no cue is aligned."""
    pairs = [(c.dvnn, alignments[c.cue_id]) for c in gold if c.cue_id in alignments]
    if not pairs:
        return math.nan
    return sum((g.I_T - g.I_F) * (o.I_T - o.I_F) < 0 for g, o in pairs) / len(pairs)
