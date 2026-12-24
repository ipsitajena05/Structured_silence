"""Move dialogues into Label Studio and annotations back out.

    python -m silence.data.label_studio tasks pilot
    python -m silence.data.label_studio import pilot a1 path/to/export.json

'tasks' writes annotation/batches/<batch>.json, taken from the split of that name or, for main
batches, from annotation/batches/<batch>.txt (one dialogue_id per line). Each annotator loads
it into their own project, with annotation/label_studio_config.xml, and exports as JSON.
'import' checks one export and writes annotation/raw/<batch>/<annotator_id>.jsonl.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from silence.common.enums import SOURCES, SPLITS
from silence.common.io import load_dialogues, write_jsonl
from silence.common.paths import ANNOTATION, DATA
from silence.common.schemas import Dialogue, RawCue

BATCHES = ANNOTATION / "batches"
RATINGS = ("raw_T", "raw_I_T", "raw_I_F", "raw_F")


def load_guest_turns() -> set[tuple[str, int]]:
    table = pd.read_csv(DATA / "guest_turns.csv")
    return set(zip(table.dialogue_id, table.turn_idx, strict=True))


def to_task(d: Dialogue, guests: set[tuple[str, int]]) -> dict[str, Any]:
    def label(speaker: str, turn_idx: int) -> str:
        if (d.dialogue_id, turn_idx) not in guests:
            return speaker.upper()
        return "relative (do not label)" if speaker == "patient" else "other clinician"

    turns = [{"speaker": label(t.speaker, t.turn_idx), "text": t.text} for t in d.turns]
    return {"data": {"dialogue_id": d.dialogue_id, "turns": turns}}


def parse_annotation(
    dialogue: Dialogue, result: list[dict], annotator_id: str, guests: set[tuple[str, int]]
) -> tuple[list[RawCue], list[str]]:
    """Cues of one annotated dialogue, and a readable message for each mistake found."""
    regions: dict[str, dict[str, Any]] = {}
    for item in result:
        value, region = item["value"], regions.setdefault(item["id"], {})
        if item["type"] == "paragraphlabels":
            region.update(value, category=value["paragraphlabels"][0])
        elif item["type"] == "choices":
            region[item["from_name"]] = int(value["choices"][0])
        elif item["type"] == "textarea":
            region[item["from_name"]] = " ".join(value["text"]).strip()

    cues, errors = [], []
    for r in regions.values():
        where = f"{dialogue.dialogue_id}, turn {r.get('start')}, {r.get('text', '')!r}"
        if "category" not in r:
            errors.append(f"{where}: no category")
            continue
        if r["start"] != r["end"]:
            errors.append(f"{where}: the span runs over more than one turn")
            continue
        turn = dialogue.turns[int(r["start"])]
        start, end = r["startOffset"], r["endOffset"]
        span = turn.text[start:end]
        if span != r["text"]:
            errors.append(f"{where}: offsets give {span!r} instead")
        elif not span.strip():
            errors.append(f"{where}: empty span")
        elif turn.speaker != "patient" or (dialogue.dialogue_id, turn.turn_idx) in guests:
            errors.append(f"{where}: not spoken by the patient")
        elif missing := [k for k in RATINGS if k not in r]:
            errors.append(f"{where}: missing {', '.join(missing)}")
        elif not any(r[k] for k in RATINGS):
            errors.append(f"{where}: all four ratings are 0")
        elif r["category"] == "other" and not r.get("note"):
            errors.append(f"{where}: category 'other' needs a note")
        else:
            start += len(span) - len(span.lstrip())
            cues.append(
                RawCue(
                    annotator_id=annotator_id,
                    dialogue_id=dialogue.dialogue_id,
                    turn_idx=turn.turn_idx,
                    span_start=start,
                    span_end=start + len(span.strip()),
                    span_text=span.strip(),
                    category=r["category"],
                    target=(r.get("target") or "").lower() or None,
                    note=r.get("note") or None,
                    **{k: r[k] for k in RATINGS},
                )
            )
    cues.sort(key=lambda c: (c.turn_idx, c.span_start))
    return cues, errors


def parse_export(
    export: list[dict],
    batch_ids: list[str],
    dialogues: dict[str, Dialogue],
    annotator_id: str,
    guests: set[tuple[str, int]],
) -> list[RawCue]:
    """All cues of one annotator's export. Raises with every problem listed at once."""
    cues, errors, done = [], [], set()
    for task in export:
        dialogue_id = task["data"]["dialogue_id"]
        submitted = [a for a in task["annotations"] if not a.get("was_cancelled")]
        if not submitted:
            continue
        if len(submitted) > 1:
            errors.append(f"{dialogue_id}: annotated {len(submitted)} times")
            continue
        done.add(dialogue_id)
        found, problems = parse_annotation(
            dialogues[dialogue_id], submitted[0]["result"], annotator_id, guests
        )
        cues += found
        errors += problems
    errors += [f"{i}: not submitted" for i in batch_ids if i not in done]
    errors += [f"{i}: not in this batch" for i in sorted(done - set(batch_ids))]
    if errors:
        raise ValueError("Fix these in Label Studio and export again:\n  " + "\n  ".join(errors))
    return cues


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("tasks")
    p.add_argument("batch")
    p = sub.add_parser("import")
    p.add_argument("batch")
    p.add_argument("annotator_id")
    p.add_argument("export", type=Path)
    args = parser.parse_args()

    dialogues = {d.dialogue_id: d for s in SOURCES for d in load_dialogues(s)}
    guests = load_guest_turns()
    task_file = BATCHES / f"{args.batch}.json"

    if args.command == "tasks":
        if args.batch in SPLITS:
            ids = [i for i, d in dialogues.items() if d.split == args.batch]
        else:
            ids = (BATCHES / f"{args.batch}.txt").read_text(encoding="utf-8").split()
        BATCHES.mkdir(parents=True, exist_ok=True)
        tasks = [to_task(dialogues[i], guests) for i in ids]
        task_file.write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(tasks)} dialogues in {task_file}")
        return

    batch_ids = [t["data"]["dialogue_id"] for t in json.loads(task_file.read_text("utf-8"))]
    export = json.loads(args.export.read_text(encoding="utf-8"))
    try:
        cues = parse_export(export, batch_ids, dialogues, args.annotator_id, guests)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    out = ANNOTATION / "raw" / args.batch / f"{args.annotator_id}.jsonl"
    write_jsonl(out, cues)
    print(f"{len(cues)} cues in {len(batch_ids)} dialogues, saved to {out}")


if __name__ == "__main__":
    main()
