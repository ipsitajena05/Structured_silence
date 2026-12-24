"""Convert the three sources to data/dialogues/{source}.jsonl.

    python -m silence.data.build_dialogues

Also writes data/id_map.csv (dialogue_id -> original id) and data/guest_turns.csv (turns
spoken by relatives or extra clinicians, who are stored as patient or doctor). Needs
data/splits.csv; on a first build make_splits.py calls parse_sources() itself.
"""

from __future__ import annotations

import ast
import hashlib
import re
import unicodedata
from collections.abc import Iterator

import pandas as pd
import yaml

from silence.common.io import write_jsonl
from silence.common.paths import CONFIGS, DATA, DIALOGUES, ROOT
from silence.common.schemas import Dialogue, Turn
from silence.data.download import EXTERNAL

CONFIG = yaml.safe_load((CONFIGS / "data.yaml").read_text(encoding="utf-8"))
MAIN_SPEAKERS = {"patient", "doctor"}
RawTurns = list[tuple[str, str]]  # (raw speaker label, text)


def normalise(text: str) -> str:
    """NFC, and single spaces inside a turn so that character offsets are unambiguous."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def parse_covid(utterances: str) -> RawTurns:
    return [tuple(u.split(":", 1)) for u in ast.literal_eval(utterances)]


def parse_aci(dialogue: str) -> RawTurns:
    """'[speaker] text' lines.

    A dozen lines have no label. All were read by hand at the pinned commit and all are the
    doctor speaking, so they extend the doctor's turn or start a new one.
    """
    turns: RawTurns = []
    for line in dialogue.splitlines():
        m = re.match(r"\s*\[(\w+)\](.*)", line)
        if m:
            turns.append((m[1], m[2]))
        elif line.strip() and turns and turns[-1][0] == "doctor":
            turns[-1] = ("doctor", f"{turns[-1][1]} {line}")
        elif line.strip():
            turns.append(("doctor", line))
    return turns


_LABELS = "|".join(sorted(map(re.escape, CONFIG["speakers"]), key=len, reverse=True))
# A label at the start of a line, or 'Doctor:' / 'Patient:' in the middle of one (4 rows).
_MTS_LABEL = re.compile(rf"^\s*\"?({_LABELS})[:.]|(?<=\s)(doctor|patient):", re.I | re.M)


def parse_mts(dialogue: str) -> RawTurns:
    text = dialogue.replace("\r\n", "\n")
    text = re.sub(r"\n\s*Sp 3\s*$", "", text)  # stray label, no text after it (1 row)
    marks = list(_MTS_LABEL.finditer(text))
    if not marks or text[: marks[0].start()].strip():
        raise ValueError(f"dialogue does not start with a speaker label: {text[:60]!r}")
    ends = [m.start() for m in marks[1:]] + [len(text)]
    return [(m[1] or m[2], text[m.end() : e]) for m, e in zip(marks, ends, strict=True)]


def to_turns(raw: RawTurns) -> tuple[tuple[Turn, ...], list[tuple[int, str]]]:
    """Normalise, drop empty turns, map speakers. Also returns (turn_idx, label) for guests."""
    turns, guests = [], []
    for label, text in raw:
        text, label = normalise(text), label.strip().lower()
        if not text:
            continue
        idx = len(turns)
        turns.append(Turn(idx, CONFIG["speakers"][label], text))
        if label not in MAIN_SPEAKERS:
            guests.append((idx, label))
    return tuple(turns), guests


def _rows() -> Iterator[tuple[str, str, str, RawTurns, str | None]]:
    """(source, orig_split, orig_id, raw turns, reference note), in a fixed order."""
    covid = pd.read_csv(ROOT / CONFIG["sources"]["covid"]["file"]).sort_values("case_id")
    for r in covid.itertuples():
        yield "covid", r.split, str(r.case_id), parse_covid(r.utterances), None
    for source, parse, id_col, note_col in (
        ("aci", parse_aci, "encounter_id", "note"),
        ("mts", parse_mts, "ID", "section_text"),
    ):
        for orig_split, path in CONFIG["sources"][source]["files"].items():
            table = pd.read_csv(EXTERNAL / source / path, keep_default_na=False)
            for r in table.to_dict("records"):
                note = unicodedata.normalize("NFC", r[note_col]).replace("\r\n", "\n").strip()
                yield source, orig_split, str(r[id_col]), parse(r["dialogue"]), note


def parse_sources() -> pd.DataFrame:
    """One row per dialogue with its permanent id. Ids follow the pinned source order."""
    rows, counts = [], {}
    for source, orig_split, orig_id, raw, note in _rows():
        counts[source] = counts.get(source, 0) + 1
        turns, guests = to_turns(raw)
        rows.append(
            {
                "dialogue_id": f"{source}-{counts[source]:04d}",
                "source": source,
                "orig_split": orig_split,
                "orig_id": orig_id,
                "turns": turns,
                "guests": guests,
                "reference_note": note,
            }
        )
    # object columns: otherwise pandas turns a missing reference note (None) into NaN
    return pd.DataFrame(rows, dtype=object)


def text_hash(turns: tuple[Turn, ...]) -> str:
    """Hash of everything that annotation offsets depend on."""
    return hashlib.sha256("\n".join(f"{t.speaker}\t{t.text}" for t in turns).encode()).hexdigest()


def main() -> None:
    df = parse_sources()
    id_map = df[["dialogue_id", "source", "orig_split", "orig_id"]].assign(
        text_sha256=df.turns.map(text_hash)
    )
    path, content = DATA / "id_map.csv", id_map.to_csv(index=False, lineterminator="\n")
    # ids and text are assigned once: a rebuild must reproduce them exactly
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise SystemExit("Rebuilt ids or text differ from data/id_map.csv. Nothing written.")
    path.write_text(content, encoding="utf-8", newline="\n")

    guests = [(r.dialogue_id, i, label) for r in df.itertuples() for i, label in r.guests]
    pd.DataFrame(guests, columns=["dialogue_id", "turn_idx", "raw_speaker"]).to_csv(
        DATA / "guest_turns.csv", index=False, lineterminator="\n"
    )

    split = pd.read_csv(DATA / "splits.csv").set_index("dialogue_id")["split"]
    for source, part in df.groupby("source"):
        write_jsonl(
            DIALOGUES / f"{source}.jsonl",
            (
                Dialogue(r.dialogue_id, source, split[r.dialogue_id], r.turns, r.reference_note)
                for r in part.itertuples()
            ),
            overwrite=True,  # safe: the text was checked against id_map.csv above
        )
        print(f"{source}: {len(part)} dialogues, {part.turns.map(len).sum()} turns")


if __name__ == "__main__":
    main()
