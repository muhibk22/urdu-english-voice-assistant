# Analysis of completed Whisper clean run 002

Run `fleurs-clean-002` completed on 30 November 2026, from 15:20:38 to 17:46:12 Asia/Karachi. Fine-tuning substantially improved development transcription, mainly for Urdu. The best development checkpoint was step 350; later updates lowered loss without improving word error rate. These are development-set findings, not final test results.

![Development performance](FLEURS_CLEAN_002_PERFORMANCE.png)

## Experiment and audit

The model is original multilingual Whisper Small, revision `973afd24965f72e36ca33b3055d56a652f456b4d`, trained on 4,699 unaugmented FLEURS Urdu/English clips. The frozen manifest SHA-256 is `ffa0a85fa8378b747bb0ca487d1ec35358dbae96eca7126055bfc493cca302d2`. Run settings were seed 42, batch size one with accumulation eight, learning rate 1e-5, ten warmup steps, BF16 autocast, FP32 model parameters, Adafactor and gradient checkpointing. It completed 500 optimizer steps, approximately 0.851 epochs; this is one seed and one configuration.

Both standalone evaluations completed all 660 development clips (267 Urdu, 393 English) with zero failures. Prediction IDs, raw references, audio checksums and decoding settings match. Both use Transformers 4.57.1, automatic language detection, greedy transcription, maximum length 448 and the same frozen normalization. Recomputing all saved raw/normalized prediction summaries reproduced the recorded results. All 500 logged training losses are finite. The selected weights' SHA-256 matches checkpoint 350: `46a4c3826c18fa3494d215d25c9eab28d05b9af9497fc1e7aa3ff7383663f33b`.

## Baseline versus selected model

All rates below are normalized corpus error rates. CER includes spaces. A WER above 100% is possible because insertions contribute to the numerator.

| Development group | Clips | Baseline WER | Selected WER | Relative WER reduction | Baseline CER | Selected CER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 660 | 55.00% | 18.43% | 66.48% | 38.51% | 6.49% |
| Urdu | 267 | 112.36% | 32.07% | 71.46% | 91.72% | 11.61% |
| English | 393 | 7.44% | 7.13% | 4.22% | 3.17% | 3.09% |

Overall normalized word edits decreased from 8,324 to 2,790 over the same 15,135 reference words. Urdu accounts for 5,508 of the 5,534 removed word edits; English accounts for 26. These corpus rates are weighted by reference length rather than averaged across languages. Overall normalized CER decreased by 83.15% relative.

The improvement also appears without normalization: raw overall WER decreased from 59.34% to 22.97%, and raw CER from 39.07% to 7.45%. It is not solely a punctuation/case normalization effect.

Paired per-clip normalized word edits improved on 308 clips, worsened on 65, and were unchanged on 287. For Urdu, 242 improved and 12 worsened. For English, 66 improved, 53 worsened and 274 were unchanged. English therefore shows a small aggregate benefit, not uniform improvement: exact normalized English transcriptions decreased from 177/393 to 170/393. No statistical-significance claim is made for this small English difference.

## Urdu script selection explains much of the large gain

Character-script analysis found 196/267 baseline Urdu predictions predominantly in Devanagari and 71 predominantly in Arabic-derived script. All 267 selected-model Urdu predictions were predominantly in Arabic-derived script. This measures output script, not an independent language-identification score.

| Urdu subset, grouped by baseline output script | Clips | Baseline normalized WER | Selected normalized WER |
| --- | ---: | ---: | ---: |
| Arabic-derived script | 71 | 43.04% | 33.48% |
| Devanagari | 196 | 138.57% | 31.54% |

The large automatic-transcription improvement includes correcting script selection. There is also a 22.22% relative WER reduction on the 71 clips where the baseline already used Arabic-derived script. Thus the benefit extends beyond the wrong-script subgroup, while the aggregate 66.48% reduction should not be presented as a pure measure of acoustic adaptation.

A useful additional development experiment would apply explicit Urdu/English hints identically to A0 and A1, alongside the existing automatic-language condition. This would help separate script/language selection effects from transcription improvements. It should be reported as a separate controlled condition, preserving these original automatic-language results. No such additional evaluation was run during this analysis.

## Learning curve and checkpoint choice

| Training step | Development normalized WER | Development loss |
| --- | ---: | ---: |
| 50 | 21.58% | 0.4368 |
| 100 | 21.13% | 0.4204 |
| 150 | 20.95% | 0.4094 |
| 200 | 19.41% | 0.3972 |
| 250 | 19.22% | 0.3923 |
| 300 | 18.94% | 0.3902 |
| **350** | **18.41%** | **0.3840** |
| 400 | 18.47% | 0.3817 |
| 450 | 18.83% | 0.3785 |
| 500 | 18.52% | 0.3775 |

The saved `selected/` model contains checkpoint 350, approximately 0.596 epochs of updates. It does not contain the last step-500 weights. Mean training loss decreased from 0.5254 over steps 1–50 to 0.2988 over steps 451–500. Development loss continued to decrease after step 350, while WER plateaued and fluctuated. Lower teacher-forced loss therefore did not guarantee better generated transcriptions. This is evidence of a recognition plateau in this run, not sufficient evidence to diagnose strong overfitting.

The early-stopping counter reached three non-improving evaluations at step 500, coinciding with the configured maximum. A longer run could behave differently with a different learning-rate schedule; these results do not establish that three epochs would improve recognition. The earlier three-epoch suggestion was a possible experiment budget, not a measured requirement. Retain checkpoint 350 as the current clean result and treat any longer run as a separately documented experiment.

## Reproducibility detail

The reloaded selected model scored 18.4143% WER in Trainer and 18.4341% in the standalone prediction runner, a difference of three word edits (0.0198 percentage points). The selected weight files match exactly. Both standalone prediction summaries reproduce from their saved predictions, and all 660 normalized reference texts survive the Trainer label-tokenization/decode round-trip unchanged. The remaining execution-path difference has not been isolated; this report uses standalone A0/A1 scoring for the paired language-level comparison and Trainer scoring for the checkpoint curve. It does not imply exact decoding reproducibility across the two paths.

## Runtime and efficiency

| Component | Observed duration |
| --- | ---: |
| Complete workflow, including startup and final scoring | 2 h 25 min 34 s |
| Pretrained baseline scoring | 11.11 min |
| Training loop, including ten scheduled development evaluations | 114.91 min |
| Those ten scheduled evaluations | 101.80 min |
| Remaining training-loop time, including updates/checkpoint overhead | 13.10 min |
| Additional reloaded-model Trainer evaluation | 10.39 min |
| Selected-model standalone scoring | 7.78 min |

Scheduled validation consumed 88.60% of the training-loop duration. Future evaluation cadence can trade checkpoint-selection resolution against runtime; reducing evaluation frequency does not itself improve recognition. The selected model's standalone scoring finished faster than baseline in this observation, but output length, caches and GPU load vary, so this is not a guaranteed architectural speedup or measured live-response latency.

## Limits and next decisions

The 946 test clips remain unevaluated. Development data was repeatedly used to select checkpoint 350, so these figures are not final held-out generalization estimates. Published FLEURS splits were preserved, but speaker IDs are unavailable; independent local train/development speaker separation and speaker-group confidence intervals are not claimed.

FLEURS read speech does not establish performance on Pakistani education questions, university names, spontaneous code-switching, microphone noise or the end-to-end assistant. The augmentation condition A2, matched-budget comparison, mixed-language recordings and final controlled test evaluation remain outstanding. Urdu WER of 32.07% still leaves substantial errors despite the large improvement.

Keep this selected clean model, investigate the script-selection effect with the controlled development ablation, and prepare the matched augmentation/domain-speech experiments. Choose additional training settings using development evidence and keep test data reserved. No additional training, export or test-set evaluation was launched by this analysis.

## Reproduction and artifacts

- Audit and aggregate results: `python -m evaluation.asr.analyze_whisper_run --run-id fleurs-clean-002`, using the existing inference environment.
- Figure: `python scripts/reporting/plot_whisper_analysis.py --run-id fleurs-clean-002`, in a separate plotting environment built from `requirements/analysis.lock.txt` (Matplotlib 3.10.7), isolated from the inference and training environments.
- Machine-readable analysis: `reports/fleurs-clean-002/FLEURS_CLEAN_002_ANALYSIS.json`.
- Figure exports: `reports/fleurs-clean-002/FLEURS_CLEAN_002_PERFORMANCE.png` and `.svg`.
- Original detailed predictions remain ignored under `reports/raw/asr/fleurs-clean-002-a0-dev/` and `reports/raw/asr/fleurs-clean-002-a1-dev/`.

No recordings, transcripts or per-clip text were added to the versioned analysis.
