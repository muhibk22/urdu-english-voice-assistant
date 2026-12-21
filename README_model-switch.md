# Branch `model-switch`: choose the speech model, A5 Medium export, remote demo

Starts from `main` at `13c5094`. Not merged.

## Changes

- **Call page speech-model switch** (`webui.py`, `webui.html`, `call.py`): next to the Qwen/Gemini switch, a
  button for every exported model in `models/asr-deploy` (a folder with `model.bin`). The choice is per browser;
  a new model loads in the background (about 15 s for Medium) without dropping the call, and stays loaded.
- **ASR Lab lanes follow the exports** (`lab.py`, `lab.html`, `config.py`): Lane A is always pretrained
  Whisper Small (A0); the next lanes are the exported models, deployed A1 first, up to `DL_LAB_MAX_LANES`
  (default 4). `DL_LAB_MODELS=A1-run003-ct2-fp16,A5-medium-ct2-fp16` picks and orders them.
  `config.asr_catalog()` lists the exports; a folder's `EXPORT.json` may set `title` and `note`.
- **Export an overnight LoRA run for the app** (`scripts/lab/export_a5_medium.py`): verifies the checkpoint and
  Whisper Medium hashes, merges the rank-16 adapters (scale 2) into Medium, converts to CTranslate2 float16 in
  `models/asr-deploy/<name>-ct2-fp16`. Default is the laptop's A5; any run folder works:
  `.venv\Scripts\python.exe scripts\lab\export_a5_medium.py --run <folder with best.json> --name A7-medium-desktop --title "A7 Medium (desktop)"`
- **Export check** (`scripts/lab/check_a5_medium.py`): decodes dev clips with the export and compares with the
  run's own cached predictions (scores only, no transcripts). Laptop A5: 45/48 clips identical, WER 7.39% vs 7.57%.
- **Remote demo passcode** (`webui.py`): off unless `DL_DEMO_PASSCODE` is set. Then requests arriving through a
  Cloudflare tunnel need the passcode (cookie, 12 h); WebSockets from the tunnel's https origin are allowed.
  Without a passcode, tunnel requests are refused (403). Local use at 127.0.0.1 is unchanged.

## Not in the repo

Model files, checkpoints, the Awaaz recordings and `.env` stay local (`models/` and data are git-ignored).

## Limitations

- On a 6 GB GPU, Qwen 2.5 7B plus extra Medium models crowd memory; replies slow down. Use Gemini, or fewer models.
- The Lab and the Call page load separate copies of the same model.
- A quick tunnel's address changes on every start; it has no uptime guarantee.
