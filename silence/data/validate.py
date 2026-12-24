"""Check the built data before anyone relies on it.

    python -m silence.data.validate

Run after every rebuild. Exits with an error if anything is wrong, and prints the hash of the
split assignment, which goes in the pre-registration.
"""

import hashlib
from collections import defaultdict

import pandas as pd

from silence.common.enums import SOURCES
from silence.common.io import load_dialogues
from silence.common.paths import DATA
from silence.data.build_dialogues import normalise, text_hash
from silence.data.make_splits import COLUMNS, patient_key


def splits_hash(splits: pd.DataFrame) -> str:
    """Hash of who is in which split. The two annotation columns may still be filled in."""
    fixed = splits[["dialogue_id", "source", "split", "orig_split"]]
    return hashlib.sha256(fixed.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def main() -> None:
    splits = pd.read_csv(DATA / "splits.csv", keep_default_na=False, dtype=str)
    hashes = pd.read_csv(DATA / "id_map.csv", dtype=str).set_index("dialogue_id").text_sha256
    dialogues = [d for s in SOURCES for d in load_dialogues(s)]
    assert list(splits.columns) == COLUMNS
    assert splits.dialogue_id.is_unique
    assert [d.dialogue_id for d in dialogues] == list(splits.dialogue_id) == list(hashes.index)
    assert [d.split for d in dialogues] == list(splits.split)

    groups = defaultdict(list)
    for d in dialogues:
        assert text_hash(d.turns) == hashes[d.dialogue_id], d.dialogue_id
        assert all(t.text and t.text == normalise(t.text) for t in d.turns), d.dialogue_id
        assert (d.reference_note is None) == (d.source == "covid"), d.dialogue_id
        if patient_key(d.turns):
            groups[d.source, " ".join(normalise(t.text).lower() for t in d.turns)].append(d)
        else:
            groups["no patient turn", d.dialogue_id].append(d)

    print(pd.crosstab(splits.source, splits.split).to_string())
    silent = [k[1] for k in groups if k[0] == "no patient turn"]
    print(f"\nno patient turn, nothing to annotate: {len(silent)} dialogues")
    for g in groups.values():
        if len({d.split for d in g}) > 1:
            print("same text in two splits:", ", ".join(f"{d.dialogue_id} ({d.split})" for d in g))
    print(f"splits hash: {splits_hash(splits)}")


if __name__ == "__main__":
    main()
