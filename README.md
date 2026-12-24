# Structured Silence

Measuring how clinical summaries lose or invent patient emotion. Naming, file formats and ownership follow `CONVENTIONS.md`.

The course pilot is in `archive/`. Nothing in there is a result.

## Setup

Python 3.11.

```
pip install -r requirements.txt
pytest
```

## Data

```
python -m silence.data.download          # ACI-Bench and MTS-Dialog, pinned commits
python -m silence.data.build_dialogues   # writes data/dialogues/{covid,aci,mts}.jsonl
python -m silence.data.validate          # checks everything, prints the splits hash
```

The dialogue files are not in git. The build fails if the text differs from the hashes in `data/id_map.csv`, so everyone works on identical text and character offsets.

- `data/splits.csv` was made once by `python -m silence.data.make_splits`. To change it before the `splits-v1` tag, edit `configs/data.yaml` or `configs/pilot_ids.txt`, delete the file and run it again. After the tag it does not change.
- `data/guest_turns.csv` lists turns by relatives and extra clinicians. They are stored as `patient` and `doctor`, because those are the only two speakers in the schema. **Affect is never annotated on them.**
- `n_tokens` is empty until the generator tags are pinned in `configs/models.yaml`.
- Licences: `data/LICENCES.md`.

## Annotation

Follow `annotation/guideline_v1.md`.

1. Each annotator installs Label Studio in its own environment: `pip install label-studio==1.23.2 "sentry-sdk<3"`. Without the second part, version 1.23.2 does not start.
2. Run `python -m silence.data.label_studio tasks pilot` once and share `annotation/batches/pilot.json`.
3. Each annotator makes their own project, pastes `annotation/label_studio_config.xml` under Labeling Setup > Custom template > Code, and imports the JSON file.
4. For each cue: click the category, select the words, **then click the marked words** to show the ratings. Submit every dialogue, also those without a cue.
5. Each annotator exports as JSON. Then, once per person:
   `python -m silence.data.label_studio import pilot a1 export.json`
   It lists any mistakes to fix in Label Studio and never overwrites earlier labels.
6. `python -m scripts.iaa pilot` prints the agreement table and saves it in `annotation/iaa/`.

## Metrics

`silence/metrics/affect.py` holds NAR, NAH, NAF and the lean-flip rate, for one dialogue at a time. N-ADR is 1 - NAR. `tests/metrics/test_affect.py` has examples worked out by hand.

A score that is undefined is NaN, not 0: NAR and NAF for a dialogue without gold cues, and the lean-flip rate when no cue is aligned.
