import pytest

from silence.common.schemas import Dialogue, Turn
from silence.data.label_studio import parse_export, to_task

DIALOGUE = Dialogue(
    "mts-0001",
    "mts",
    "pilot",
    (
        Turn(0, "doctor", "How are you?"),
        Turn(1, "patient", "I am scared."),
        Turn(2, "patient", "Us too."),
    ),
)
GUESTS = {("mts-0001", 2)}


def region(turn, start, end, text, ratings=(4, 0, 0, 0), category="fear", **texts):
    base = {
        "start": str(turn),
        "end": str(turn),
        "startOffset": start,
        "endOffset": end,
        "text": text,
    }
    items = [
        {
            "id": "r",
            "type": "paragraphlabels",
            "from_name": "category",
            "value": {**base, "paragraphlabels": [category]},
        }
    ]
    for name, r in zip(("raw_T", "raw_I_T", "raw_I_F", "raw_F"), ratings, strict=False):
        items.append(
            {
                "id": "r",
                "type": "choices",
                "from_name": name,
                "value": {**base, "choices": [str(r)]},
            }
        )
    for name, t in texts.items():
        items.append(
            {"id": "r", "type": "textarea", "from_name": name, "value": {**base, "text": [t]}}
        )
    return items


def run(result):
    export = [{"data": {"dialogue_id": "mts-0001"}, "annotations": [{"result": result}]}]
    return parse_export(export, ["mts-0001"], {"mts-0001": DIALOGUE}, "a1", GUESTS)


def test_good_cue_is_trimmed_and_converted():
    (cue,) = run(region(1, 4, 11, " scared", (3, 1, 0, 0), target=" Cough "))
    assert (cue.turn_idx, cue.span_start, cue.span_end, cue.span_text) == (1, 5, 11, "scared")
    assert (cue.dvnn.as_tuple(), cue.target, cue.note) == ((0.75, 0.25, 0, 0), "cough", None)


def test_dialogue_without_cues_is_valid():
    assert run([]) == []


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (region(1, 0, 6, "scared"), "offsets give"),
        (region(0, 0, 3, "How"), "not spoken by the patient"),
        (region(2, 0, 2, "Us"), "not spoken by the patient"),
        (region(1, 5, 11, "scared", (4, 0)), "missing raw_I_F, raw_F"),
        (region(1, 5, 11, "scared", (0, 0, 0, 0)), "all four ratings are 0"),
        (region(1, 5, 11, "scared", category="other"), "needs a note"),
    ],
)
def test_mistakes_are_reported(result, message):
    with pytest.raises(ValueError, match=message):
        run(result)


def test_unsubmitted_dialogue_is_reported():
    with pytest.raises(ValueError, match="mts-0001: not submitted"):
        parse_export([], ["mts-0001"], {}, "a1", GUESTS)


def test_task_marks_relatives():
    speakers = [t["speaker"] for t in to_task(DIALOGUE, GUESTS)["data"]["turns"]]
    assert speakers == ["DOCTOR", "PATIENT", "relative (do not label)"]
