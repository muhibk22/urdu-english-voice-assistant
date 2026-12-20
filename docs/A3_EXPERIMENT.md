# A3 · Pakistani English and Urdu–English speech

## Run once or resume

From PowerShell on the machine with the existing project and both environments, run

~~~powershell
Set-Location -LiteralPath 'C:\FES Work\DL project'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_a3.ps1
~~~

Append `-PrepareOnly` to verify the cache, convert audio and freeze the schedule without starting training. That mode also records [aggregate preparation statistics](../reports/data/URDUSPEECH_A3_001.json). The ordinary command uses the prepared files.

Keep the machine awake and the terminal open. Free GPU memory by closing any idle Lab or local model server before the run. No credentials or external language model are needed. The launcher checks the original three lab model hashes, verifies or repairs the source cache, prepares and checks the manifest, trains, selects, exports to FP16, scores all four models and writes the comparison. Existing FLEURS runs and the Call model stay in place.

| Location | Contents |
|---|---|
| `runs/A3-001/status.json` | Current stage or error |
| `runs/A3-001/` | PowerShell transcripts, pinned controls and effective training configuration |
| `data/public/urduspeech/<revision>/` | Source index, transcription files, selection, audio and checksum record |
| `data/urduspeech-a3-001/pilot/` | PCM audio, manifest and actual group counts and durations |
| `checkpoints/A3-001/attempt-*/` | Progress, training events, checkpoint state, provenance and selected weights |
| `models/asr-deploy/A3-001-ct2-fp16/` | Candidate export for evaluation only |
| `reports/raw/asr/A3-001/` | Local per-utterance outputs, kept out of Git |
| `reports/A3-001/RESULTS.md` and `results.json` | Final tables, checkpoint history, differences, settings and hashes |

Use the same command after an interruption. A process lock prevents simultaneous launches. Partial downloads are verified by hash. The trainer resumes from the most recent structurally complete checkpoint in its own attempt. If none exists, the interrupted directory remains intact and another attempt starts from the original weights. A Windows access violation triggers one automatic recovery attempt. Once the last step or early stopping is reached, the runner can reconstruct the selected directory from the saved best checkpoint. It verifies the copied weights before export. A completed launch is a no-op. The optional `-Smoke` switch uses a separate local namespace and a two-update subset. Its scores have no experimental significance.

## Question and controls

Does a new training recipe that includes naturally mixed speech and Pakistani English reduce mixed-language word errors without losing Urdu or English performance? The three controls are A0, A1 run 003 step 1,176 and A2 run 001 step 350. The [12-card pilot](../reports/checks/CARDS_AUTO_001.md) already exposed all local examples to analysis. Treat those as a diagnostic. The development set is used for selection. Neither supports a claim about unseen admissions speakers. No FLEURS test audio or UrduSpeech benchmark audio is decoded. A final generalization claim needs independently reviewed recordings or an independently verified, disjoint benchmark after freezing the model.

## Source selection

[ASLP-lab UrduSpeech](https://huggingface.co/datasets/ASLP-lab/UrduSpeech/tree/16dd380cfd9049a3db7f06a98e878086916bf833/corpus), revision `16dd380cfd9049a3db7f06a98e878086916bf833`. Credit Attia Nafees ul Haq, Zeyu Zhu, Jingbin Hu, ChunJiang He and Lei Xie, [UrduSpeech](https://arxiv.org/abs/2605.17846). The publisher specifies CC BY 4.0. This experiment selects, filters, resamples and splits a subset. The released training transcripts are model-generated and the authors assessed a sample. Confidence scores can miss incorrect words, attribution and accent labels. The mixed-script filter is a proxy for switching. It cannot distinguish English loanwords from a sustained switch.

The 15 GB budget applies to source WAV bytes. Select from the corpus folders only using seed 42, matching filename, speaker ID, at least three words, confidence at least 0.90 and listed duration 2–25 seconds. Require Latin letters for English, Urdu-script letters for Urdu, and both for mixed. Prioritize interviews, roadside interviews, podcasts, vlogs and reviews, then clips at most 14 seconds. Drop duplicate audio hashes. Allocate 4 GB to English, 3.5 GB to Urdu and the remaining capacity to mixed speech. There was less eligible English audio than the initial budget. The exact inputs are pinned by the selection SHA-256 in `training/prepare_urduspeech.py`.

| Selected source | WAV files | Bytes |
|---|---:|---:|
| US-CS | 7,814 | 8,770,683,968 |
| US-EngPk | 2,600 | 2,729,226,100 |
| US-Std | 3,440 | 3,499,943,428 |
| Total | 13,854 | 14,999,853,496 |

## Preparation

1. Assign each published speaker label consistently by SHA-256 of `42/<speaker_id>` modulo 100. Values below 12 enter the development pool. All other labels enter the training pool. IDs may repeat across content categories or differ for one person. This enforces separation of published labels only. Source identities were not independently verified.
2. Use the shuffled selection order. Average channels, use a polyphase filter to resample to 16 kHz, bound peaks and save PCM16 mono. Reject invalid, near-silent or overlength audio and duration disagreements above the greater of 1.5 s and 25%. Keep the complete waveform. Exclude empty or repeated normalized references, duplicate audio and labels longer than 440 tokenizer IDs.
3. Take 120 eligible clips per language group for development. Cap training at approximately 7.25 hours mixed, 3.25 hours Pakistani English and 3 hours Urdu. Include approximately 1.5 hours from the pinned [Google FLEURS](https://huggingface.co/datasets/google/fleurs) English training split, CC BY 4.0, as rehearsal for English retention. Extend that sample slightly to make the count divisible by 16. Actual hours depend on eligibility. Keep the original published FLEURS split and missing-speaker information. Never use its development or test audio for A3 training.
4. Keep literal mixed transcripts. For training only, use the language token for the script with more word tokens, resolving ties to Urdu. Do not force a language at inference. Verify file hashes, unique IDs, transcript and audio disjointness, label grouping, PCM format and 30-second limit.

## Training and interpretation

Start from pinned multilingual Whisper Small. Use [the run configuration](../configs/urduspeech-a3-001.json), seed 42, one GPU, BF16 autocast, Adafactor, linear learning-rate decay from 5e-6 after ten warmup updates, effective batch eight and no additional augmentation. Maximum three epochs. Evaluate and checkpoint every half epoch. Patience is three evaluations. The development score is the mean of three corpus WERs so each language group has equal influence. The earliest checkpoint attaining the lowest score wins. The trainer may warn that it does not automatically load the best model. A3 copies it from disk after training.

Compare all four models through the same faster-whisper path on the same development files and separately on the familiar 12 OGG files. Use CUDA FP16, automatic detection, beam one, temperature zero, no previous text and no internal VAD filter. Score each decode with cleanup enabled and disabled using the same frozen normalization. Report substitutions, insertions, deletions, pooled WER and CER, per-group WER and CER and macro WER. Also count mixed outputs containing both scripts and exact normalized Latin token matches per clip after cleanup. These are diagnostic measures, with no credit for transliteration. The main deployment comparison uses cleanup enabled. Inspect the mixed, English and Urdu rates separately even when macro WER improves. A drop in mixed WER accompanied by a rise in either monolingual rate is a trade-off. The run changes the training data, budget and learning rate together. It cannot isolate the causal contribution of any one change. No automatic deployment or claim of statistical significance is made.
