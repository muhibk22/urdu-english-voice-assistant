# Speech recognition results on the self-collected dataset • 21 December 2026

The self-collected dataset includes 3,497 accepted recordings from 42 registered speaker IDs (276.7 minutes). Training used 2,500 clips from 28 IDs, validation used 478 from seven and testing used 519 from seven. The 1,751 mixed, 883 English and 863 Urdu recordings cover university admissions. Speaker IDs may represent repeat volunteers.

Five desktop runs finished and were evaluated on the same 519 held-out recordings (6,055 reference words). A7 had the lowest mixed-language WER, the primary selection metric. A5 had the lowest overall WER and lowest monolingual error rates. Both results apply to scripted admissions speech. The evidence is insufficient to establish that augmentation improves recognition across speakers.

## Held-out performance

WER and CER are percentages. Exact counts require the entire normalized transcript to match. Elapsed minutes cover the step-zero checkpoint timestamp through final development validation, excluding setup, augmentation preparation and test scoring.

| Run | Training | Selected step | Mixed WER | Urdu WER | English WER | Overall WER | CER | Exact /519 | Minutes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A3 | Small full | 783 | 9.04 | 13.05 | 3.05 | 8.55 | 4.06 | 247 | 46.6 |
| A4 | Small full after FLEURS 003 | 939 | 8.84 | 11.01 | 3.45 | 8.04 | 4.07 | 256 | 43.0 |
| A3-LoRA | Small LoRA | 626 | 14.09 | 22.15 | 4.97 | 13.84 | 6.43 | 175 | 52.8 |
| A5 | Medium LoRA | 626 | 6.80 | 10.81 | 2.06 | 6.62 | 3.30 | 297 | 96.4 |
| A7 | Medium LoRA with augmentation | 939 | 6.57 | 11.67 | 2.52 | 6.84 | 3.21 | 289 | 96.7 |

Each local run completed three epochs (939 updates), with checkpoints ranked by mixed development WER, macro WER and earlier step, in that order. The selected models are the original development selections. No checkpoint was reselected from test scores.

## What changed during local training?

| Run | Dev overall WER before → selected | Dev mixed WER before → selected |
|---|---:|---:|
| A3 | 70.81 → 7.53 | 110.07 → 8.23 |
| A4 | 38.08 → 6.81 | 56.56 → 7.63 |
| A3-LoRA | 70.44 → 12.34 | 109.32 → 13.38 |
| A5 | 49.73 → 6.66 | 79.59 → 7.48 |
| A7 | 49.73 → 6.77 | 79.59 → 6.95 |

The starting models were scored on development only. Quantify improvement over those baselines on that split. No direct held-out improvement versus an unadapted model can be claimed from these files. WER above 100% is possible through insertions.

## Paired comparisons

Differences below are percentage points. Negative values favour the first run. Intervals are exploratory 95% percentile intervals from 50,000 paired resamples of seven speaker IDs with replacement (seed 42), recomputing pooled WER from word edits and reference lengths. They do not cover training randomness. Speaker counts ranged from 1 to 148 clips. With few speakers and one seed, interpret intervals cautiously.

| First minus second | Overall WER difference [interval] | Mixed WER difference [interval] |
|---|---:|---:|
| A7 − A5 | +0.21 [−0.29, +0.68] | −0.23 [−0.93, +0.25] |
| A4 − A3 | −0.51 [−0.87, −0.14] | −0.20 [−1.13, +0.53] |
| A3 − A3-LoRA | −5.28 [−6.53, −3.84] | −5.05 [−6.16, −3.61] |
| A5 − A3-LoRA | −7.22 [−8.56, −5.30] | −7.29 [−8.85, −5.24] |

- Augmentation changed 206 mixed errors to 199 across 3,030 mixed words. Seven more English errors and 13 more Urdu errors raised total edits from 401 to 414. A7 led on mixed WER for three speaker IDs, tied three and lost one. The comparison uses separately selected checkpoints. Noise robustness was not evaluated here.
- The FLEURS start helped Small primarily in Urdu (198 to 167 errors). Its six fewer mixed errors were offset by six more English errors.
- Small full training beat Small LoRA on every language. Full training used a peak learning rate of 0.00001 and FP32 weights, while LoRA used 0.0001 with a BF16 backbone. This is a comparison of configurations. Medium LoRA also beat Small LoRA under the same adaptation settings.
- On mixed prompts, 1,101 of 1,173 Latin-script reference tokens aligned exactly for A5 and 1,111 for A7. This measures match to the expected script, including proper nouns. It does not establish spontaneous switching ability.
- A5 scored 6.49% WER on 214 individually approved clips and 6.71% on 305 bulk-approved clips. A7 scored 6.98% and 6.74%. Bulk acceptance does not certify verbatim references. These subsets differ in composition.

## Scope and next evaluation

The desktop used its eight-hour budget, then spent about 32 minutes on test scoring. F6 paused at step 1,320 of 1,764. Its best completed public-dev evaluation was 15.06% WER at 1,176. A6 has no desktop result. The laptop summary was unavailable during this audit. Do not treat F6 as a local score or count duplicate A5 runs as independent seeds.

For a live demonstration, retain A7 as the primary mixed-language candidate and A5 as the clean comparison. Evaluate both on a separately collected spontaneous set, with names, numbers, corrections and mid-sentence switches. Measure latency on the same hardware. Keep the existing held-out scores frozen.

## Verification

The audit recomputed pooled and per-language WER/CER from 2,595 saved predictions, checked best checkpoint digests and development ranking, and found no shared speaker IDs, audio hashes or normalized transcripts between local train/dev and test. Different IDs cannot rule out repeat volunteers. No additional inference was run. Reproduce from the project root with the training Python and module training.night_audit. The audit writes paired-desktop.json beside the original desktop results folder.
