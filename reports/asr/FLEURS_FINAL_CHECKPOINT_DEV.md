# Final Whisper checkpoints on FLEURS development data

6 December 2026

**Neither final checkpoint meets both targets.** Run 003 step 1,176 has the lowest English WER among the evaluated checkpoints that meet the Urdu ceiling. Run 002 step 350 gives the best English WER of the four.

Run 002 step 500 made 47 fewer English word edits than the selected run 003 model. It still missed the English target by 23 edits and exceeded the Urdu ceiling by 164 edits. Run 003 step 1,764 increased both error rates relative to its own selected checkpoint and missed the English and Urdu limits by 77 and 21 edits, respectively.

## Decision rule and evaluation

We used the limits recorded before scoring. To recover the English result from run 002 step 350, a checkpoint needs at most **590 English word edits out of 8,275 words (7.13% WER)**. To preserve the best Urdu result from run 003 step 1,176, it needs at most **2,031 Urdu word edits out of 6,860 words (29.61% WER)**. We applied the limits to exact counts before rounding.

The two final checkpoints were decoded on the RTX 4070 using the existing standalone Transformers evaluator. The four evaluations use identical 660 clips with 393 English and 267 Urdu, matching audio hashes, references, automatic language detection, greedy decoding, BF16 autocast, FP32 weights and the existing normalizer. All four evaluations completed without clip failures. The audit reproduced the saved WER and CER from all four prediction files and matched the loaded model hashes to the named checkpoints. The 946 public test clips remain reserved. [Structured results and provenance](FLEURS_FINAL_CHECKPOINT_DEV.json)

## Normalized word and character error rates

Word edit counts are in parentheses. WER and character error rate (CER) are corpus rates. Lower values are better. The final standalone overall WERs differ slightly from the Trainer logs (18.52% for run 002 and 17.98% for run 003). The table uses standalone scores throughout to keep the evaluation path consistent.

| Run | Checkpoint | English WER (edits) | English CER | Urdu WER (edits) | Urdu CER | Overall WER | Overall CER | English target | Urdu ceiling |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 002 | 350 (selected) | 7.13% (590) | 3.09% | 32.07% (2,200) | 11.61% | 18.43% | 6.49% | Yes | No |
| 002 | 500 (final) | 7.41% (613) | 3.15% | 32.00% (2,195) | 11.70% | 18.55% | 6.56% | No | No |
| 003 | 1,176 (selected) | 7.98% (660) | 3.48% | 29.61% (2,031) | 10.60% | 17.78% | 6.32% | No | Yes |
| 003 | 1,764 (final) | 8.06% (667) | 3.64% | 29.91% (2,052) | 10.68% | 17.96% | 6.45% | No | No |

## How each final checkpoint changed

Each row compares the final checkpoint to the selected checkpoint from the same run. A negative change means fewer word edits.

| Run | Language | Clips with fewer edits | Same | More | Net word edits | WER change (percentage points) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 002 | English | 14 | 349 | 30 | +23 | +0.28 |
| 002 | Urdu | 68 | 130 | 69 | −5 | -0.07 |
| 003 | English | 18 | 350 | 25 | +7 | +0.08 |
| 003 | Urdu | 66 | 132 | 69 | +21 | +0.31 |

The lowest overall WER among the four checkpoints is 17.78% at Run 003 step 1,176. The language thresholds govern this comparison because pooled WER can hide an English–Urdu trade-off.

## Reproduce the final-checkpoint evaluations

The evaluator requires a new output directory for each run. To repeat either command, choose a fresh path under `reports/raw/`. The selected-model results used here are the saved standalone evaluations from the two original runs. [Run 002 results](../fleurs-clean-002/FLEURS_CLEAN_RUN.md) · [Run 003 results](../fleurs-clean-003/FLEURS_CLEAN_RUN.md)

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& .\.venv-train\Scripts\python.exe -B -u -m evaluation.asr.evaluate_whisper_transformers --config configs/fleurs-a1-run-002.json --model checkpoints/fleurs-a1-clean-run-002/checkpoint-500 --split dev --device cuda --output reports/raw/asr/fleurs-clean-002-step-500-dev
& .\.venv-train\Scripts\python.exe -B -u -m evaluation.asr.evaluate_whisper_transformers --config configs/fleurs-a1-run-003.json --model checkpoints/fleurs-a1-clean-run-003/checkpoint-1764 --split dev --device cuda --output reports/raw/asr/fleurs-clean-003-step-1764-dev
```

The two new decoding passes took 7.4 and 7.6 minutes, excluding model loading. Detailed summaries (git-ignored): `reports/raw/asr/fleurs-clean-002-step-500-dev/summary.json` and `reports/raw/asr/fleurs-clean-003-step-1764-dev/summary.json`.
