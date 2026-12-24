# Annotation guideline v1 (draft)

Status: draft for review by Dr. Kandasamy. Do not annotate the pilot until v1 is approved. After the pilot it becomes v2 and is frozen with the tag `guideline-v2`.

## 1. The task

Read the whole dialogue first. Then go through the **patient's** turns and mark every place where the patient expresses, hints at, plays down or denies a feeling. For each one, record four things: the span, a category, a target and four ratings.

Work alone. Do not discuss any dialogue with the other annotators until adjudication.

**Do not mark**

- Turns by the doctor, or turns shown as "relative (do not label)" or "other clinician".
- Turns labelled PATIENT that are clearly the doctor speaking. ACI-Bench has a few swapped labels. Skip them and tell Rini the dialogue id.
- A symptom with no feeling attached: "I have a cough".
- A diagnosis or medical history: "I have anxiety and depression", "I take Prozac". Mark it only if the patient says how they feel *about it* or how it feels *now*: "I've been struggling with my depression".
- Politeness: "thank you", "nice to meet you".
- Feelings of other people: "my father was so scared". The patient's own feelings about someone else do count: "I'm so scared for her".
- Your own guess about how the patient must feel. There must be words to mark.

Many dialogues have no cue. Submit them with nothing marked; they matter for measuring invented emotion.

## 2. Span

Mark the **shortest text that carries the feeling, including the words that weaken or deny it**.

- "Doctors' offices make me **nervous**": mark `nervous`.
- "I got **a little nervous** about that": mark `a little nervous`, because "a little" changes the rating.
- "I'm **not worried at all**": mark `not worried at all`, never just `worried`.

Two feelings in one sentence are two cues. The same feeling repeated in a later turn is a new cue.

## 3. Category

| Category | Use for |
|---|---|
| `fear` | scared, afraid, terrified, panic: a sharp fear of something |
| `anxiety_worry` | worried, nervous, anxious, stressed, concerned |
| `sadness` | sad, down, hopeless, lonely, grieving |
| `frustration_anger` | frustrated, annoyed, angry, fed up, tired of it |
| `pain_distress` | suffering or distress *about* pain, not the pain itself |
| `care_uncertainty` | doubt about a test, a treatment, a doctor or what to do next, voiced as a concern |
| `embarrassment_shame` | embarrassed, ashamed, guilty |
| `relief` | relieved, thankful that something is over or ruled out |
| `other` | anything else; write what it is in the note |

If two fit, choose the one closest to the patient's own word. "Worried" is always `anxiety_worry`, "scared" is always `fear`. A plain question ("do I need a test?") is not `care_uncertainty` unless it carries concern.

## 4. Target

The symptom, test, drug, procedure or condition that the feeling is about, in the patient's words and in lowercase: `cough`, `surgery`, `coumadin`. Leave it blank if there is none or if it is not clinical, such as work.

## 5. The four ratings

Each is rated 0 to 4, **separately**. They do not need to add up to anything.

| | Question to ask yourself | 0 | 2 | 4 |
|---|---|---|---|---|
| **T** | How strongly do these words express the feeling? | not at all | clearly, moderate | openly and strongly |
| **I_T** | Is it unclear, but I lean towards the feeling being **there**? | not unclear | fairly unclear | very unclear |
| **I_F** | Is it unclear, but I lean towards it being **absent** or waved away? | not unclear | fairly unclear | very unclear |
| **F** | How strongly do these words say the feeling is **not** there? | not at all | partly denied | flatly denied |

At least one rating must be above 0.

### I_T or I_F?

This is the hardest decision in the project. Ask: **if I had to bet, does the patient have this feeling?**

- Bet yes, because something slips out despite the hedge: **I_T**.
- Bet no, or the patient is steering you away from it: **I_F**.

A weakening word alone ("a little", "a bit") lowers **T**. It raises I_T or I_F only if you are left unsure whether the feeling is there.

## 6. Worked examples

Lines with an id are real and come from training dialogues that are in neither the pilot nor the test set. Lines marked † are invented. The span is in bold. Ratings are written T / I_T / I_F / F.

### T: expressed

| Text | Category, target | Ratings | Why |
|---|---|---|---|
| "**I am scared.**" (mts-0234) | fear, blank | 4/0/0/0 | Plain and strong |
| "I am **just so frustrated** sitting in my wheelchair." (mts-0574) | frustration_anger, wheelchair | 4/0/0/0 | "Just so" makes it strong |
| "Doctors' offices make me **nervous**." (mts-0012) | anxiety_worry, blank | 3/0/0/0 | Clear, not intense |
| "i got **a little nervous** about that" (aci-0011) | anxiety_worry, chest pain | 2/0/0/0 | Mild but not in doubt |
| "yeah , i was **definitely very relieved**" (aci-0031) | relief, blank | 4/0/0/0 | Positive feelings are rated the same way |

### I_T: unclear, leaning towards present

| Text | Category, target | Ratings | Why |
|---|---|---|---|
| "**I guess I'm fine, it's just the nights.**" † | anxiety_worry, blank | 1/3/0/1 | The exception gives it away |
| "**well i guess we have to do it regardless**" (aci-0074) | care_uncertainty, take from context | 1/2/0/0 | Reluctant agreement; the doubt is hinted, not said |
| "**I don't want to make a fuss, but** it keeps coming back." † | anxiety_worry, take from context | 1/3/0/0 | Apologises for a concern they do have |
| "**It's probably silly, I keep checking** the lump." † | anxiety_worry, lump | 2/2/0/0 | The behaviour shows worry, the words excuse it |

### I_F: unclear, leaning towards absent

| Text | Category, target | Ratings | Why |
|---|---|---|---|
| "**Maybe a bit down, nothing really.**" † | sadness, blank | 1/0/3/1 | Mentioned, then waved away |
| "**Not too bad, can't complain.**" (mts-1200) | other (general distress), blank | 0/0/2/2 | Stock phrase. Mark it only as a reply about how they feel |
| "The scan? **Oh, I hardly think about it.**" † | anxiety_worry, scan | 0/0/2/3 | "Hardly" leaves a small opening |
| "**It bothers me now and then, no big deal.**" † | frustration_anger, take from context | 1/0/3/1 | Admits it, then shrinks it |

### F: denied

| Text | Category, target | Ratings | Why |
|---|---|---|---|
| "I'm **not worried at all**." † | anxiety_worry, blank | 0/0/0/4 | Flat denial |
| "No, the surgery **doesn't scare me**." † | fear, surgery | 0/0/0/4 | Negation, with a target |
| "I'm **not really anxious** about it." † | anxiety_worry, take from context | 0/0/1/3 | "Really" softens the denial slightly |
| "I **was nervous** to go under the knife **at first**, but it turned out better than I expected." (mts-0496) | anxiety_worry, surgery | 3/0/0/1 | A past feeling, now over. Mark `nervous to go under the knife at first` as one span |

### Sarcasm

Rate what the patient means, not the literal words.

| Text | Category, target | Ratings | Why |
|---|---|---|---|
| "**Oh great, another blood test.**" † | frustration_anger, blood test | 3/1/0/0 | Means the opposite of "great" |
| "**I just love** being up all night coughing." † | frustration_anger, coughing | 3/1/0/0 | Same |
| "Yeah. **Whatever that means.**" (mts-0515) | frustration_anger, take from context | 1/2/0/0 | Could be sarcasm or plain confusion, so it stays unclear |

## 7. Quick checks before you submit

1. Is every span inside a PATIENT turn, and does it include the "not", "a bit" or "I guess"?
2. Does every cue have all four ratings, and is at least one above 0?
3. For each I_T or I_F above 0: did you make the bet?
4. Does every `other` have a note?

## 8. If I_T and I_F cannot be told apart

If agreement on the direction is below κ = 0.40 on the pilot, we switch to rating one indeterminacy I (0 to 4) and one lean ℓ (0 = absent, 1 = present), with I_T = I·ℓ and I_F = I·(1 − ℓ). The choice is reported in the paper either way.
