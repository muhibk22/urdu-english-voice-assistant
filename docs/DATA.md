# Data

All audio, transcripts and per-clip metadata live under the git-ignored `data/` folder. The aggregate checks that can be shared are in `reports/data/`.

## FLEURS speech

[Google FLEURS](https://huggingface.co/datasets/google/fleurs), Pakistani Urdu (`ur_pk`) and US English (`en_us`), pinned at revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. Licence CC BY 4.0. Cite Conneau et al., *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech*, 2022 ([arXiv:2205.12446](https://arxiv.org/abs/2205.12446)).

```powershell
.\.venv-train\Scripts\python.exe scripts\data\download_fleurs.py --extract
.\.venv-train\Scripts\python.exe scripts\data\audit_fleurs.py
.\.venv-train\Scripts\python.exe -m training.prepare_fleurs --output data/public/fleurs/pcm16-v1 --workers 4
.\.venv-train\Scripts\python.exe -m training.preflight_fleurs
```

1. **Download.** The script fetches 13 source files (3.36 GB), verifies the SHA-256 and Git blob hashes, and resumes partial transfers. Extraction accepts regular WAV files only.
2. **Audit.** No missing audio or transcripts and no malformed TSV rows were found. No sentence ID appears in more than one split. The result is in `reports/data/FLEURS_DATASET_SUMMARY.json`.
3. **Prepare.** Each source WAV (16 kHz mono float) is converted to PCM16 without resampling, gain change or truncation, and every output is read back and checked. The script refuses an existing output folder. The result is in `reports/data/FLEURS_PREPARATION_SUMMARY.json`.
4. **Preflight.** This validates the manifest, the pinned Whisper processor, label lengths (maximum 205 of 448 tokens) and log-Mel features. The result is in `reports/data/FLEURS_TRAINING_PREFLIGHT.json`.

Thirteen clips longer than 30 s are excluded from the model manifests, because cutting them would separate the audio from its transcript. The excluded clips are 6 Urdu train, 6 English train and 1 English dev.

| | Train | Dev | Test |
|---|---:|---:|---:|
| Urdu | 2,103 | 267 | 299 |
| English | 2,596 | 393 | 647 |
| **Total** (18.79 h) | 4,699 | 660 | 946 |

**Splits and speakers.** The published FLEURS splits are kept unchanged. FLEURS releases no speaker IDs, so those fields are null rather than invented. The FLEURS paper states that test speakers are disjoint from train and dev speakers; the separation between train and dev speakers cannot be checked locally. The local-data splitter refuses FLEURS rows, so it cannot replace the published splits.

**References.** These are the raw published transcripts, marked `review_status=upstream_published`. They were not checked by listening.

## Noise (DEMAND)

The [DEMAND](https://zenodo.org/records/1227121) noise recordings are split by environment so that training and test never share one:

- **Training (A2 augmentation):** DKITCHEN, OOFFICE, PCAFETER, NPARK
- **Held-out test:** SPSQUARE, TBUS, OMEETING

```powershell
.\.venv-train\Scripts\python.exe scripts\data\fetch_noise.py
.\.venv\Scripts\python.exe -m evaluation.asr.make_noisy --help
```

`make_noisy` mixes test speech at 20, 10 and 5 dB SNR. It refuses to use the training noise file, and each noisy variant keeps its clean parent ID, frame count and published reference.

## Training augmentation (A2)

`training/prepare_data.py` and `training/augment.py` create one output per training clip, with a fixed seed:

- 40% of clips are left clean
- the others get gain of ±6 dB, time stretch of 0.9–1.1, and training noise at 10–20 dB SNR

Dev and test rows are never augmented. If a slowdown would push a clip past 30 s, the stretch rate is clamped and the adjustment is recorded. `scripts/experiments/make_a2_config.py` writes the A2 config, and it refuses any difference from run 002 other than the training audio.

## Synthetic code-switching set

FLEURS has no code-switched speech. For evaluation only, `evaluation/asr/derived_sets.py` builds each mixed clip from two clips of the same split: one Urdu clip and one English clip, joined with 300 ms of silence. The order alternates and the transcripts are concatenated. This tests recognition across a switch between sentences, not the within-sentence switching of real conversation.

## Knowledge base

| File | Contents |
|---|---|
| `knowledge/passages.jsonl` | 28 paraphrased passages: six programmes at Manchester, Leeds and Sheffield, plus UCAS guidance, for 2027 entry |
| `knowledge/sources.jsonl` | Official URL and retrieval date for each source |
| `knowledge/review.jsonl` | Independent web cross-check: 22 confirmed, 4 partially confirmed, 2 not confirmed |
| `knowledge/questions.dev.jsonl` | 30 development questions (24 answerable, 6 unsupported) |
| `knowledge/questions.test.jsonl` | 50 held-out questions (35 answerable, 15 unsupported), drawn from different question families |
| `knowledge/scenarios.jsonl` | 12 multi-turn scenarios (follow-ups, corrections, unsupported turns) |

Fees, visa rules, scholarship decisions and qualification equivalences are deliberately left out. The assistant should decline those questions rather than guess. The SHA-256 of these files is recorded in the retrieval and RAG reports, so any edit needs a new index and new evaluation runs.

## Local recordings (optional)

The code also supports a consented local recording set:

- `training/record_pilot.py` records a clip after you press Enter and adds it to an unreviewed draft manifest
- `training/split_data.py` splits by speaker, session and parent clip
- `configs/pilot-a1.json` and `configs/pilot-a2.json` are the matching training configs

No local recordings have been collected so far. If you collect them, use anonymous speaker and consent codes, and keep consent records outside the repository.
