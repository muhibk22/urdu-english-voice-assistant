# Automatic ASR comparison on 12 admissions recordings

19 December 2026 · RTX 4070 · [Aggregate metrics and model hashes](CARDS_AUTO_001.json)

A2 made six fewer word edits than A0 on 116 reference words. All six came from Urdu. A2 matched A0 on pooled English and mixed WER. **This pilot offers no evidence of an overall mixed-language WER gain over A0.** Four examples per category from one familiar speaker cannot establish which system is best for new speakers.

## Primary result with lab cleanup

| Lane | Urdu | English | Mixed | Edits | Pooled WER | Pooled CER | Macro WER |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · A0 | 60.47% | 31.43% | 89.47% | 71 | 61.21% | 63.38% | 60.46% |
| B · A1 run 003 | 46.51% | 40.00% | 102.63% | 73 | 62.93% | 36.95% | 63.05% |
| C · A2 run 001 | 46.51% | 31.43% | 89.47% | 65 | 56.03% | 33.50% | 55.80% |

Language columns use 43 Urdu, 35 English and 38 mixed words. Macro WER averages the three language rates equally. Pooled CER counts spaces after normalization. Insertions allow WER over 100%. The mixed references contain 19 Latin-script tokens. None of the three systems emitted a single Latin letter on the four mixed cards. This penalizes transliterated terms as well as recognition errors. The A2 lead on Urdu does not resolve that failure.

## Same decoded segments with lab cleanup off

| Model | Urdu | English | Mixed | Edits | Pooled WER | Pooled CER |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 60.47% | 137.14% | 186.84% | 145 | 125.00% | 106.40% |
| A1 run 003 | 46.51% | 45.71% | 102.63% | 75 | 64.66% | 37.60% |
| A2 run 001 | 46.51% | 37.14% | 94.74% | 69 | 59.48% | 34.48% |

Both views retain the base no-speech check. Cleanup removed 74 A0 edits, two A1 edits and four A2 edits. The A0 result is particularly sensitive to repetitions. The two tables measure application performance and the effect of cleanup on that performance.

## Paired word errors after cleanup

| Prompt | A0 | A1 | A2 |
|---|---:|---:|---:|
| ur-1 | 15 | 12 | 11 |
| en-1 | 2 | 2 | 2 |
| mx-1 | 11 | 11 | 9 |
| en-2 | 0 | 2 | 0 |
| ur-2 | 3 | 2 | 2 |
| mx-2 | 10 | 8 | 7 |
| en-3 | 1 | 1 | 1 |
| ur-3 | 4 | 2 | 3 |
| mx-3 | 5 | 9 | 9 |
| en-4 | 8 | 9 | 8 |
| ur-4 | 4 | 4 | 4 |
| mx-4 | 8 | 11 | 9 |

On the first two mixed prompts A2 saved five edits compared with A0. On the last two it added five. A lower overall number hides this variation.

## Reproduction

The inputs are the 12 numbered OGG files in the project. Each is resampled to 16 kHz mono. Every lane uses faster-whisper 1.2.1, CTranslate2 4.9.1, CUDA FP16, automatic language, transcription, beam one, temperature zero, no previous-text conditioning and no internal VAD filter. No local file was used to train a model. A1 uses step 1,176 and A2 uses step 350. Their training budgets differ, so this comparison cannot identify the isolated effect of augmentation.

The original A0 and A1 normalized hypotheses matched the saved file-based pilot. The prior forced-Urdu lane remains in the historical report. An independent pass through the Lab WebSocket with manual recording boundaries reproduced all 36 word-edit counts. Separate forced-Urdu and forced-English connections returned their requested languages. Browser microphone capture and endpointing may differ.

From the project root, use a fresh output directory for each repeat.

```powershell
.\.venv\Scripts\python.exe -B -u -m evaluation.asr.lab_compare --output reports/raw/asr/cards-auto-002
```

New per-file transcripts and file hashes remain in ignored raw output. The [A3 protocol](../../docs/A3_EXPERIMENT.md) keeps this familiar pilot separate from development selection.
