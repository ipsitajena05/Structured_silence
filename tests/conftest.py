import pytest

from silence.common.dvnn import DVNN
from silence.common.schemas import GoldCue, RawCue


@pytest.fixture
def gold():
    def make(n: int, dvnn: tuple, category: str = "fear") -> GoldCue:
        return GoldCue(
            f"aci-0001.c{n:02d}", "aci-0001", 0, 0, 4, "text", category, None, DVNN(*dvnn), 3, ()
        )

    return make


@pytest.fixture
def raw():
    def make(who, start, end, ratings=(4, 0, 0, 0), category="fear", turn=0) -> RawCue:
        return RawCue(
            who, "aci-0001", turn, start, end, "x" * (end - start), category, None, *ratings
        )

    return make
