"""The double-valued neutrosophic number shared by every module (CONVENTIONS.md section 4)."""

from __future__ import annotations

import math
from dataclasses import dataclass

EPSILON = 0.01  # floor for I_F and F before DVNWA
COMPONENTS = ("T", "I_T", "I_F", "F")
RAW_MAX = 4  # annotators rate 0-4


@dataclass(frozen=True)
class DVNN:
    """Degrees in the fixed order (T, I_T, I_F, F), each in [0, 1]."""

    T: float
    I_T: float
    I_F: float
    F: float

    def __post_init__(self) -> None:
        for name, value in zip(COMPONENTS, self.as_tuple(), strict=True):
            if not 0.0 <= value <= 1.0:  # also rejects NaN
                raise ValueError(f"{name}={value} is outside [0, 1]")

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.T, self.I_T, self.I_F, self.F)

    def to_dict(self) -> dict[str, float]:
        return dict(zip(COMPONENTS, self.as_tuple(), strict=True))

    @classmethod
    def from_dict(cls, d: dict[str, float]) -> DVNN:
        return cls(**{c: float(d[c]) for c in COMPONENTS})

    @classmethod
    def from_raw(cls, raw_T: int, raw_I_T: int, raw_I_F: int, raw_F: int) -> DVNN:
        """Normalise four 0-4 integer ratings."""
        return cls(*(r / RAW_MAX for r in (raw_T, raw_I_T, raw_I_F, raw_F)))


ZERO = DVNN(0.0, 0.0, 0.0, 0.0)  # what an unaligned gold cue is compared with


def dvnn_distance(a: DVNN, b: DVNN) -> float:
    """Normalised Euclidean distance, range 0-1."""
    return math.dist(a.as_tuple(), b.as_tuple()) / 2


def i_bar(d: DVNN) -> float:
    """Collapsed indeterminacy, min(1, I_T + I_F)."""
    return min(1.0, d.I_T + d.I_F)


def broumi_score(d: DVNN) -> float:
    """Broumi et al. (2018) score applied through i_bar."""
    return (2 + d.T - i_bar(d) - d.F) / 3
