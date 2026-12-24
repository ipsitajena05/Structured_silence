"""Agreement report for one annotation batch.

    python -m scripts.iaa pilot

Reads annotation/raw/<batch>/*.jsonl and writes annotation/iaa/<batch>.json.
"""

import argparse
import json
import math

from silence.common.io import read_jsonl
from silence.common.paths import ANNOTATION
from silence.common.schemas import RawCue
from silence.metrics.agreement import agreement_report

FALLBACK_KAPPA = 0.40  # memo section 2, step 3


def render(r: dict) -> str:
    def row(name: str, value: float, target: str, n: str) -> str:
        shown = "undefined" if math.isnan(value) else f"{value:.3f}"
        return f"{name:<28}{shown:>10}   {target:<16}{n}"

    two, full = f"{r['n_units_two_or_more']} cues", f"{r['n_units_all']} cues"
    lines = [
        "cues per annotator: " + ", ".join(f"{a} {n}" for a, n in r["n_cues"].items()),
        row("span F1, exact", r["span_f1_mean"]["exact"], "", "mean of pairs"),
        row("span F1, partial", r["span_f1_mean"]["partial"], "target >= 0.70", "mean of pairs"),
        row("category, Fleiss kappa", r["category_kappa"], "target >= 0.60", full),
        *(
            row(f"{c}, Krippendorff alpha", v, "target >= 0.667", two)
            for c, v in r["degree_alpha"].items()
        ),
        row(
            "hedge direction, kappa",
            r["direction_kappa"],
            "target >= 0.60",
            f"{r['n_units_hedged']} cues",
        ),
    ]
    k = r["direction_kappa"]
    if math.isnan(k):
        lines.append("Direction kappa is undefined: too few hedged cues, or all ratings agree.")
    elif k < FALLBACK_KAPPA:
        lines.append("Direction kappa is below 0.40: on the pilot, switch to the fallback scheme.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch")
    batch = parser.parse_args().batch
    files = sorted((ANNOTATION / "raw" / batch).glob("*.jsonl"))
    if len(files) < 2:
        raise SystemExit(f"Need at least two annotators in annotation/raw/{batch}/")
    cues = [RawCue(**r) for f in files for r in read_jsonl(f)]
    report = agreement_report(cues, [f.stem for f in files])
    out = ANNOTATION / "iaa" / f"{batch}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(render(report))


if __name__ == "__main__":
    main()
