"""Inter-annotator agreement (memo section 2)."""

from __future__ import annotations

import math
from itertools import combinations

import krippendorff
import numpy as np

from silence.common.dvnn import COMPONENTS
from silence.common.schemas import RawCue

Unit = dict[str, RawCue]  # one matched cue: annotator_id -> that annotator's version


def overlap(a: RawCue, b: RawCue) -> int:
    """Number of shared characters; 0 if the cues are in different turns."""
    if (a.dialogue_id, a.turn_idx) != (b.dialogue_id, b.turn_idx):
        return 0
    return max(0, min(a.span_end, b.span_end) - max(a.span_start, b.span_start))


def _iou(a: RawCue, b: RawCue) -> float:
    shared = overlap(a, b)
    return shared / (a.span_end - a.span_start + b.span_end - b.span_start - shared)


def match_cues(cues: list[RawCue]) -> list[Unit]:
    """Group cues from different annotators that mark the same text.

    Best-overlapping pairs are joined first, and a group never holds two cues by the same
    annotator. Cues that nobody else marked come back as groups of one. Category is ignored,
    because category agreement is measured on the matched groups.
    """
    cues = sorted(
        cues, key=lambda c: (c.dialogue_id, c.turn_idx, c.span_start, c.span_end, c.annotator_id)
    )
    group = [{i} for i in range(len(cues))]
    pairs = [
        (_iou(cues[i], cues[j]), i, j)
        for i, j in combinations(range(len(cues)), 2)
        if cues[i].annotator_id != cues[j].annotator_id and overlap(cues[i], cues[j])
    ]
    for _, i, j in sorted(pairs, key=lambda p: (-p[0], p[1], p[2])):
        merged = group[i] | group[j]
        if len({cues[k].annotator_id for k in merged}) == len(merged):
            for k in merged:
                group[k] = merged
    return [{cues[k].annotator_id: cues[k] for k in g} for i, g in enumerate(group) if i == min(g)]


def span_f1(a: list[RawCue], b: list[RawCue], exact: bool = False) -> float:
    """F1 between two annotators' spans, matched one to one. NaN if neither marked anything."""
    if not a and not b:
        return math.nan
    if exact:
        keys = [
            {(c.dialogue_id, c.turn_idx, c.span_start, c.span_end) for c in side} for side in (a, b)
        ]
        return 2 * len(keys[0] & keys[1]) / (len(keys[0]) + len(keys[1]))
    matched = sum(len(u) == 2 for u in match_cues(a + b))
    return 2 * matched / (len(a) + len(b))


def fleiss_kappa(ratings: list[list[object]]) -> float:
    """Fleiss' kappa. Each row holds one item's labels, one per rater. NaN if undefined."""
    if not ratings:
        return math.nan
    n = len(ratings[0])
    if n < 2 or any(len(r) != n for r in ratings):
        raise ValueError("every item needs the same number (at least 2) of ratings")
    labels = sorted({x for r in ratings for x in r}, key=str)
    counts = np.array([[r.count(x) for x in labels] for r in ratings], dtype=float)
    observed = ((counts**2).sum(axis=1) - n).mean() / (n * (n - 1))
    expected = ((counts.sum(axis=0) / counts.sum()) ** 2).sum()
    return math.nan if expected == 1 else float((observed - expected) / (1 - expected))


def alpha_interval(units: list[Unit], annotators: list[str], component: str) -> float:
    """Krippendorff's alpha (interval) for one degree, on cues marked by at least two."""
    units = [u for u in units if len(u) >= 2]
    data = np.array(
        [[getattr(u[a].dvnn, component) if a in u else np.nan for u in units] for a in annotators]
    )
    if len(np.unique(data[~np.isnan(data)])) < 2:
        return math.nan
    return float(krippendorff.alpha(reliability_data=data, level_of_measurement="interval"))


def agreement_report(cues: list[RawCue], annotators: list[str], min_i: float = 0.3) -> dict:
    """Every statistic in the memo's agreement table, with the counts behind it."""
    by = {a: [c for c in cues if c.annotator_id == a] for a in annotators}
    if unknown := {c.annotator_id for c in cues} - set(annotators):
        raise ValueError(f"cues from unlisted annotators: {sorted(unknown)}")
    units = match_cues(cues)
    full = [u for u in units if len(u) == len(annotators)]

    def total_i(u: Unit) -> float:
        return sum(c.dvnn.I_T + c.dvnn.I_F for c in u.values()) / len(u)

    # tolerance: thirds of quarters do not sum exactly in floating point
    hedged = [u for u in full if total_i(u) >= min_i - 1e-9]
    pairs = list(combinations(annotators, 2))
    f1 = {
        kind: {f"{a}-{b}": span_f1(by[a], by[b], exact=kind == "exact") for a, b in pairs}
        for kind in ("exact", "partial")
    }
    return {
        "annotators": annotators,
        "n_cues": {a: len(by[a]) for a in annotators},
        "n_units_all": len(full),
        "n_units_two_or_more": sum(len(u) >= 2 for u in units),
        "n_units_hedged": len(hedged),
        "span_f1": f1,
        "span_f1_mean": {k: float(np.mean(list(v.values()))) for k, v in f1.items()},
        "category_kappa": fleiss_kappa([[u[a].category for a in annotators] for u in full]),
        "degree_alpha": {c: alpha_interval(units, annotators, c) for c in COMPONENTS},
        "direction_kappa": fleiss_kappa(
            [[u[a].dvnn.I_T > u[a].dvnn.I_F for a in annotators] for u in hedged]
        ),
    }
