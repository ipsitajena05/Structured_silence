"""Create data/splits.csv once.

    python -m silence.data.make_splits

ACI-Bench and MTS-Dialog keep their original splits (train and valid -> dev, test -> test).
COVID dialogues are drawn at random with a fixed seed, and repeated questions always land in
the same split. Pilot dialogues are listed by hand in configs/pilot_ids.txt.
"""

from __future__ import annotations

import random
import re

import pandas as pd

from silence.common.paths import CONFIGS, DATA
from silence.data.build_dialogues import CONFIG, parse_sources

COLUMNS = ["dialogue_id", "source", "split", "orig_split", "annotated", "affect_bearing"]


def patient_key(turns) -> str:
    """Patient text without case and punctuation: equal keys mean a repeated question."""
    text = " ".join(t.text for t in turns if t.speaker == "patient").lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def read_pilot_ids() -> list[str]:
    lines = (CONFIGS / "pilot_ids.txt").read_text(encoding="utf-8").splitlines()
    return [line.split("#")[0].strip() for line in lines if line.split("#")[0].strip()]


def assign(df: pd.DataFrame, pilot: list[str], covid_dev: int, seed: int) -> pd.Series:
    """Split per dialogue_id."""
    split = {
        r.dialogue_id: "test" if r.orig_split.startswith("test") else "dev"
        for r in df[df.source != "covid"].itertuples()
    }
    covid = df[(df.source == "covid") & ~df.dialogue_id.isin(pilot)]
    keys = covid.turns.map(patient_key)
    if set(keys) & set(df[df.dialogue_id.isin(pilot)].turns.map(patient_key)):
        raise ValueError("a pilot dialogue has a duplicate outside the pilot")
    groups = [list(g) for _, g in covid.dialogue_id.groupby(keys)]
    random.Random(seed).shuffle(groups)
    n_dev = 0
    for g in groups:
        to_dev = n_dev + len(g) <= covid_dev
        n_dev += len(g) if to_dev else 0
        split.update(dict.fromkeys(g, "dev" if to_dev else "test"))
    for dialogue_id in pilot:
        if split.get(dialogue_id) == "test":
            raise ValueError(f"{dialogue_id} is in an original test set, so it cannot be pilot")
        split[dialogue_id] = "pilot"
    return df.dialogue_id.map(split)


def main() -> None:
    path = DATA / "splits.csv"
    if path.exists():
        raise SystemExit("data/splits.csv already exists. Splits are made once.")
    df = parse_sources()
    cfg = CONFIG["splits"]
    df["split"] = assign(df, read_pilot_ids(), cfg["covid_dev"], cfg["seed"])
    df["annotated"], df["affect_bearing"] = "false", ""
    df[COLUMNS].to_csv(path, index=False, lineterminator="\n")
    print(pd.crosstab(df.source, df.split))


if __name__ == "__main__":
    main()
