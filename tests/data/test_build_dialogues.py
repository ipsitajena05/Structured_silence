import pandas as pd
import pytest

from silence.common.schemas import Turn
from silence.data.build_dialogues import parse_aci, parse_covid, parse_mts, to_turns
from silence.data.make_splits import assign


def test_parse_covid():
    raw = parse_covid("['patient: is it 38.5: high?', 'doctor: yes']")
    assert to_turns(raw)[0] == (Turn(0, "patient", "is it 38.5: high?"), Turn(1, "doctor", "yes"))


def test_aci_unlabelled_line_is_the_doctor():
    turns, _ = to_turns(
        parse_aci("[doctor] all right .\nlook here .\n[patient] okay .\nnext one .")
    )
    assert [(t.speaker, t.text) for t in turns] == [
        ("doctor", "all right . look here ."),
        ("patient", "okay ."),
        ("doctor", "next one ."),
    ]


def test_mts_odd_rows():
    text = '"Doctor: Hi.  \r\nPatient: No. Doctor: Sure?\r\n'
    text += "Guest_family. I am his wife.\r\n.\r\nDoctor: "
    turns, guests = to_turns(parse_mts(text))
    assert [(t.speaker, t.text) for t in turns] == [
        ("doctor", "Hi."),
        ("patient", "No."),
        ("doctor", "Sure?"),
        ("patient", "I am his wife. ."),
    ]
    assert guests == [(3, "guest_family")]


def test_unknown_speaker_stops_the_build():
    with pytest.raises(KeyError):
        to_turns([("nurse", "hello")])


def test_assign():
    rows = [("aci-0001", "aci", "train", "a"), ("aci-0002", "aci", "test1", "b")]
    rows += [(f"covid-{i:04d}", "covid", "train", "same?" if i < 3 else f"q{i}") for i in range(10)]
    df = pd.DataFrame(rows, columns=["dialogue_id", "source", "orig_split", "turns"])
    df["turns"] = [(Turn(0, "patient", t),) for t in df.turns]
    for seed in range(20):
        s = dict(zip(df.dialogue_id, assign(df, ["covid-0009"], 4, seed), strict=True))
        assert (s["aci-0001"], s["aci-0002"], s["covid-0009"]) == ("dev", "test", "pilot")
        assert s["covid-0000"] == s["covid-0001"] == s["covid-0002"]
        assert sum(v == "dev" for k, v in s.items() if k.startswith("covid")) == 4
    with pytest.raises(ValueError):
        assign(df, ["aci-0002"], 4, 0)
