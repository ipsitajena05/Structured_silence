"""Record types exchanged between modules (CONVENTIONS.md sections 5 and 6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from silence.common.dvnn import DVNN, ZERO
from silence.common.enums import CATEGORIES, SOURCES, SPEAKERS, SPLITS


def _check(value: str, allowed: tuple[str, ...], name: str) -> None:
    if value not in allowed:
        raise ValueError(f"{name}={value!r} is not one of {allowed}")


@dataclass(frozen=True)
class Turn:
    turn_idx: int
    speaker: str
    text: str

    def __post_init__(self) -> None:
        _check(self.speaker, SPEAKERS, "speaker")


@dataclass(frozen=True)
class Dialogue:
    dialogue_id: str
    source: str
    split: str
    turns: tuple[Turn, ...]
    reference_note: str | None = None
    n_tokens: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check(self.source, SOURCES, "source")
        _check(self.split, SPLITS, "split")
        if [t.turn_idx for t in self.turns] != list(range(len(self.turns))):
            raise ValueError(f"{self.dialogue_id}: turn_idx is not 0..n-1")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Dialogue:
        return cls(**{**d, "turns": tuple(Turn(**t) for t in d["turns"])})


@dataclass(frozen=True)
class GoldCue:
    cue_id: str
    dialogue_id: str
    turn_idx: int
    span_start: int
    span_end: int
    span_text: str
    category: str
    target: str | None
    dvnn: DVNN
    n_annotators: int
    annotator_ids: tuple[str, ...]
    target_cui: str | None = None

    def __post_init__(self) -> None:
        _check(self.category, CATEGORIES, "category")
        if self.span_end - self.span_start != len(self.span_text):
            raise ValueError(f"{self.cue_id}: offsets do not match the length of span_text")
        if self.dvnn == ZERO:
            raise ValueError(f"{self.cue_id}: a gold cue cannot have all four degrees at 0")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GoldCue:
        return cls(
            **{
                **d,
                "dvnn": DVNN.from_dict(d["dvnn"]),
                "annotator_ids": tuple(d["annotator_ids"]),
            }
        )


@dataclass(frozen=True)
class RawCue:
    """One annotator's cue, before adjudication (annotation/raw/<batch>/<annotator_id>.jsonl)."""

    annotator_id: str
    dialogue_id: str
    turn_idx: int
    span_start: int
    span_end: int
    span_text: str
    category: str
    target: str | None
    raw_T: int
    raw_I_T: int
    raw_I_F: int
    raw_F: int
    note: str | None = None

    def __post_init__(self) -> None:
        _check(self.category, CATEGORIES, "category")
        if self.dvnn == ZERO:
            raise ValueError(f"{self.dialogue_id} turn {self.turn_idx}: all four ratings are 0")

    @property
    def dvnn(self) -> DVNN:
        return DVNN.from_raw(self.raw_T, self.raw_I_T, self.raw_I_F, self.raw_F)


@dataclass(frozen=True)
class Assertion:
    """One affect assertion that a judge found in a system output."""

    assertion_id: str
    category: str
    target: str | None
    dvnn: DVNN

    def __post_init__(self) -> None:
        _check(self.category, CATEGORIES, "category")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Assertion:
        return cls(**{**d, "dvnn": DVNN.from_dict(d["dvnn"])})


@dataclass(frozen=True)
class Thresholds:
    theta_s: float
    theta_i: float
    theta_f: float


@dataclass(frozen=True)
class SystemConfig:
    """Config keys of CONVENTIONS.md section 7. Values come from configs/, never from here."""

    lambda_dispersion: float
    alpha_source_weight: float
    thresholds: Thresholds
    top_k: int
    token_budget: int
    k_samples: int
    min_agree: int
    temperature_gen: float
    top_p: float
    max_new_tokens: int
    num_ctx: int
    ablation: str | None = None
