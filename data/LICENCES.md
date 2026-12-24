# Dataset licences (checked 23 Dec 2026)

| Source | Licence | Where it is stated | Can we release the text? |
|---|---|---|---|
| ACI-Bench | CC BY 4.0 | README of github.com/wyim/aci-bench | Yes, with attribution |
| MTS-Dialog | CC BY 4.0 | README and LICENSE.txt of github.com/abachaa/MTS-Dialog | Yes, with attribution |
| COVID dialogues (MedDialog-EN) | **Unknown** | Hugging Face card of `UCSD26/medical_dialog`: licence "unknown", copyright stays with the source websites | **Not without permission** |

The course report says MedDialog is under the MIT licence. We found no source for that, so the paper must not repeat it.

Open question for Dr. Kandasamy: the MedDialog text is already in this repository (`data/raw/`, `data/processed/`, `archive/results/`). Before the repository is released with the paper, decide whether to remove it and publish only ids, offsets and labels.
