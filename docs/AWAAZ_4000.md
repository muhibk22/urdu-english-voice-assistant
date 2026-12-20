# Awaaz admissions study • 4,000-card collection plan

## What changed

Awaaz gained 2,080 read-aloud prompts in 26 packets. The original 1,920 cards, including their order, wording and split assignments, matched the pre-expansion snapshot. All 26 new invitations returned the expected packet ID and size on a read-only check. Use Participant invitation links in the live dashboard. The original seed files and PDF kits predate this expansion. Keep using -SkipImport on redeploy.

| Role | Original cards | New invitations | Added cards | Total |
|---|---:|---|---:|---:|
| Train | 1,440 | P25–P42 | 1,440 | 2,880 |
| Development | 240 | P43–P46 | 320 | 560 |
| Final test | 240 | P47–P50 | 320 | 560 |

Total planned mix is 2,000 mixed, 1,000 English and 1,000 Urdu cards. Counts describe prompts. Recorded hours, unique speakers, accepted clips and ASR gains remain to be measured.

## Collection

- Assign one fresh speaker per new link when possible. Recruit for development and test alongside training. Use different people across splits, including handovers, prior packets and pilot speakers. Check the confidential participant log before sending a link. Session IDs alone cannot prove speaker independence. Resolve conflicts before training and keep test speakers out of every training run.
- Distribute accent backgrounds, device types and recording conditions across splits. Avoid making all test speakers come from a single classroom, city or phone model. Encourage natural pace and usual pronunciation. Avoid background music and third-party speech. Request a new take if a word is dropped. Never ask volunteers to read out real credentials or personal records.
- Review consent and audio before acceptance. Transcribe what was actually said, keeping English words in Latin script and Urdu in Urdu script. Flag omissions, transliterations, clipping, substitutions and mismatched prompts. Use the same written policy for acronyms, dates and numbers across splits. Keep a separate, consented spontaneous speech evaluation if claiming generalisation beyond reading.
- After export, verify speaker and audio-hash disjointness and rerun text overlap checks on reviewed references. Report accepted counts and minutes per split, language and speaker. Keep augmentation in training only.

## Reasoning and checks

The [12-clip pilot](../reports/checks/CARDS_AUTO_001.md) found no Latin letters in mixed outputs despite 19 Latin reference tokens. The new prompts include corrections, requests for clarification, grades, funding, entry routes, travel, application errors and interviews. The 1,040 new mixed cards have 520 English-first and 520 Urdu-first openings. Of these, 324 go from English to Urdu once, 260 from Urdu to English once and 456 switch multiple times by written script. Script changes are an annotation proxy. Names and acronyms may not be linguistic switches. The new material includes 910 statements and 1,170 questions.

The generator uses 80 rows of five phrasings. Three phrasings per row are reserved for training and one each for development and test. Each packet gets one variant per row. Each training frame is filled six times across different packets and each development or test frame four times. Topics and vocabulary intentionally overlap. In the verified snapshot, 4,000 distinct prompts remained after project normalization. No new prompt shared a contiguous six-word sequence with another split, although shorter phrases recur. These tests do not rule out semantic similarity.

## Analysis before opening the local test set

Freeze a training and scoring plan before selection. Compare A0, A1 run 003 and A2 with the same automatic language detection and decoding. For the local adaptation comparison, start from the same checkpoint and match update budget, data, seeds and evaluation schedule between clean and augmented runs. Use development data only for model selection. Track mixed WER as primary alongside English and Urdu WER, CER and speaker-level results. Record Latin token retention, English-first and Urdu-first breakdowns and errors in amounts, dates and names. Keep strict WER primary. Freeze any alternative spellings for secondary analysis before looking at test predictions. Report paired differences with speaker-level uncertainty and disclose small speaker counts. Evaluate the frozen models once on the held-out local test set.

## Private local artifacts

Under data/local/outputs/admissions-voices-20, live-4000-prompts.jsonl is the full snapshot and four-new.jsonl is the new-card annotation file. Join on card id even after packet changes. The generator and frames are in artifacts/recording-kit-v1, with seed 400026 and the vocabulary bank in variety.py. Keep transcripts, recordings, profiles, invitation files and database imports out of Git.

Verified live JSONL SHA-256 `3cf449b530f32484e3b4f57435e41a66874d031f7a02af177d6e8b604e44bfb0`.
