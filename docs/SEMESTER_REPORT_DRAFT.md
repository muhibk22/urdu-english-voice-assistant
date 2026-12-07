# Real-Time Urdu-English Conversational Voice Agent Using Deep Learning

M Muhib Khan, Faizan Mahdi

Draft report. Sections 1–4 describe the system and methods. Section 5.1 gives the development results. The held-out, augmentation, RAG, clarity and latency results are in `reports/FINAL_RESULTS.md`; copy them from there.

## 1 Problem and objectives

The assistant answers students' questions about university admissions, programmes, entry requirements and application steps in Urdu, English and mixed Urdu-English speech. Two deep learning questions are tested:

1. Does fine-tuning multilingual Whisper Small improve recognition over the original model (WER, CER), and does audio augmentation improve it further, especially in background noise and when the language switches?
2. Does giving a fixed transformer language model retrieved, verified university passages (RAG) improve the factual accuracy and relevance of its answers compared with the same model without retrieval?

## 2 System

Microphone audio is segmented by Silero VAD (configurable minimum speech, minimum silence and activation threshold). Each utterance is transcribed by Whisper Small (the selected fine-tuned checkpoint exported to CTranslate2, INT8 on CPU) with automatic language detection. The transcript and the last user turns form a retrieval query; multilingual E5-small embeddings (query/passage prefixes, normalized vectors, cosine top-3) select passages from a dated knowledge snapshot. A fixed local transformer LLM (Qwen2.5 7B via Ollama, temperature 0, fixed seed) receives the system rules, bounded conversation history (6 turns), the evidence and the question. Citation IDs and URLs are removed before Piper neural TTS speaks the reply: the Urdu voice for any text containing Urdu script, the English voice otherwise. LiveKit handles real-time audio, turn taking and barge-in cancellation. Every turn logs VAD end-of-speech, ASR, retrieval, first LLM chunk, first generated audio and playback start.

## 3 Data

**Speech.** Google FLEURS Pakistani Urdu (ur_pk) and US English (en_us), revision 70bb2e84, CC BY 4.0: 6,318 clips downloaded and checksum-verified, converted to 16 kHz mono PCM16. 13 clips longer than 30 s were excluded. Published splits are preserved: train 4,699 (Urdu 2,103, English 2,596), development 660 (267, 393), test 946 (299, 647), 18.79 h. No sentence ID, normalized transcript or audio hash is shared across splits. FLEURS publishes no speaker IDs, so speaker independence between train and development cannot be verified locally.

**Language switching.** FLEURS contains no code-switched speech. For evaluation only, each Urdu clip of a split is joined to an English clip of the same split with 300 ms silence, alternating order, and their published transcripts are joined (`evaluation/asr/derived_sets.py`). This measures recognition across an inter-sentential language switch; it is synthetic and does not represent intra-sentential conversational code-switching.

**Noise.** DEMAND (Thiemann et al., 2013; Zenodo 1227121; the page lists CC BY 4.0 in its rights field and CC BY-SA 3.0 in its description). Training noise: DKITCHEN, OOFFICE, PCAFETER, NPARK. Held-out noise: SPSQUARE, TBUS, OMEETING. The environments do not overlap. Test variants are mixed at 20, 10 and 5 dB SNR with a fixed per-utterance noise offset.

**Knowledge base.** 28 passages for six programmes at Manchester, Leeds and Sheffield plus UCAS application guidance, for 2027 entry, each with official URL and retrieval date. An independent web cross-check (`knowledge/review.jsonl`) confirmed 22 passages, partially confirmed 4 and could not confirm 2 (Manchester pages block automated access). Development questions: 30 (24 answerable, 6 unsupported). Held-out questions: 50 (35 answerable, 15 unsupported), written from different passages than the development families.

## 4 Methods

**ASR training.** All runs start from the original `openai/whisper-small` weights (revision 973afd24, SHA-256 1d773488...). Transformers Seq2SeqTrainer, Adafactor, learning rate 1e-5 with 10 warmup steps and linear decay, BF16 autocast with FP32 weights, batch 1 with gradient accumulation 8, gradient checkpointing, seed 42, task `transcribe`, per-example language prefix (ur/en). Checkpoints are selected on development normalized WER with early stopping (patience 3). The test split was never given to the trainer.

| Condition | Training data | Budget |
|---|---|---|
| A0 | none (original weights) | - |
| A1 run 002 (matched control) | clean FLEURS train | 500 updates, dev eval every 50 |
| A1 run 003 (longer schedule) | clean FLEURS train | 1,764 updates (3 epochs), dev eval every 294 |
| A2 run 001 | same rows; 40% left clean, others gain ±6 dB, time-stretch 0.9 to 1.1 and DEMAND training noise at 10 to 20 dB SNR | identical to run 002 |

A2 differs from run 002 only in the training audio (`scripts/experiments/make_a2_config.py` refuses any other difference).

**Selection and freeze.** The deployed checkpoint is chosen on development data by a rule registered before A2 training (`configs/selection_rule.json`: lowest pooled development WER). Before any held-out decoding, `reports/asr/FINAL_FREEZE.json` records model hashes, decoding settings, normalization and test manifests. The evaluator refuses held-out decoding for any model not in the freeze.

**ASR evaluation.** Greedy decoding, automatic language detection (plus a forced-language A0 control), Transformers backend for every model, normalization v1 (NFC, Latin lower-case, punctuation to space, Arabic yeh/kaf and digit unification; CER counts spaces). Corpus WER and CER per language and condition. Paired bootstrap 95% intervals resample clean parents together with their noisy variants. Without speaker IDs these intervals are optimistic. The CT2 export used by the live system is compared with the Transformers model on 100 development clips.

**RAG evaluation.** The same model, temperature, history and common rules are used with and without retrieval. Only the evidence message changes: without retrieval the model is told no passages are supplied and to apply the same uncertainty rule. Automatic measures: expected-fact recall, correct abstention on unsupported questions, over-abstention, answers containing numbers found in neither the question nor the corpus, and citation validity. Blind human ratings (`evaluation/rag/score_answers.py`) are the reference measure for relevance.

**Speech clarity and latency.** Clarity: the 30 Urdu, English and mixed TTS stimuli are transcribed by Whisper (ASR round trip), giving an objective intelligibility proxy. Human listener ratings can be added with `evaluation/tts/score_tts.py`. Latency: (a) an offline pipeline benchmark on the held-out questions (synthetic spoken input, stage times, ASR error propagation into retrieval); (b) live sessions, from VAD end-of-speech to playback start.

## 5 Results

### 5.1 Development results already measured (660 clips)

All values below were reproduced independently from saved predictions.

| Model | Urdu WER | Urdu CER | English WER | English CER | Overall WER | Overall CER |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 112.36 | 91.72 | 7.44 | 3.17 | 55.00 | 38.51 |
| A1 run 002 (step 350) | 32.07 | 11.61 | 7.13 | 3.09 | 18.43 | 6.49 |
| A1 run 003 (step 1,176) | 29.61 | 10.60 | 7.98 | 3.48 | 17.78 | 6.32 |

Paired bootstrap, change against A0 in WER percentage points: run 002 Urdu -80.3 [-93.1, -68.7], English -0.31 [-0.73, +0.12]; run 003 Urdu -82.8 [-95.6, -71.1], English +0.53 [+0.04, +1.04]. A0 wrote 196 of 267 Urdu clips mainly in Devanagari. On the 71 clips A0 already wrote in Urdu script, WER fell from 43.0% to 33.5% (run 002) and 30.6% (run 003). Much of the headline Urdu gain is therefore script and language-ID correction. The forced-language A0 control in `FINAL_RESULTS.md` quantifies the rest. In run 003, development loss reached its minimum at step 588 and then rose while training loss kept falling, which indicates overfitting.

### 5.2 Results produced by the final run

Copy from `reports/FINAL_RESULTS.md`:

- Development: A0 with forced language, A2, and A1 vs A2 bootstrap
- Held-out clean and noisy (20/10/5 dB) for A0, A0-hint, A1 run 002, A1 run 003 and A2
- Language-switching sets (development and held-out)
- Export parity
- Retrieval on held-out questions; RAG vs no-RAG automatic measures (development and held-out)
- Multi-turn scenarios
- TTS intelligibility
- End-to-end pipeline latency and live latency

## 6 Discussion and limitations (complete after results)

- FLEURS is read speech; US English does not represent Pakistani-accented English.
- The switching set is synthetic and inter-sentential only. Fine-tuning used no code-switched recordings, because no consented recordings were collected.
- No speaker IDs means the confidence intervals are optimistic.
- Automatic RAG measures are proxies. The abstention patterns and fact lists can miss paraphrases.
- TTS clarity is measured by ASR round trip, not human listeners, unless ratings are added.
- The latency boundary is playback start, not measured acoustic output.
- Report negative findings as measured, for example if A2 does not beat A1.

## 7 Reproducibility

Environments: `requirements/app.lock.txt` (.venv), `requirements/train-cuda.lock.txt` (.venv-train, PyTorch 2.8.0+cu128, Transformers 4.57.1). Everything after the existing A1 runs is produced by `scripts/run_pipeline.ps1`. Configurations, manifest hashes, seeds, model hashes and the freeze record are saved with the results.

## References

- Conneau et al., FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech, 2022.
- Radford et al., Robust Speech Recognition via Large-Scale Weak Supervision (Whisper), 2022.
- Wang et al., Multilingual E5 Text Embeddings, 2024.
- Thiemann, Ito, Vincent, DEMAND: Diverse Environments Multichannel Acoustic Noise Database, 2013.
- Lewis et al., Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks, 2020.
