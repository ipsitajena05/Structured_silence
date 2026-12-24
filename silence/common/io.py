"""Reading and writing records. Every result file goes through here."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from silence.common.paths import DIALOGUES, PROMPTS
from silence.common.schemas import Dialogue, GoldCue


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8", newline="\n") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, records: Iterable[Any], overwrite: bool = False) -> None:
    """Write dicts or dataclasses, one per line. Refuses to replace a file by default."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w" if overwrite else "x", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(asdict(r) if is_dataclass(r) else r, ensure_ascii=False) + "\n")


def load_dialogues(source: str) -> list[Dialogue]:
    return [Dialogue.from_dict(d) for d in read_jsonl(DIALOGUES / f"{source}.jsonl")]


def load_gold_cues(path: Path) -> list[GoldCue]:
    return [GoldCue.from_dict(d) for d in read_jsonl(path)]


def load_prompt(name: str) -> str:
    return (PROMPTS / f"{name}.txt").read_text(encoding="utf-8")
