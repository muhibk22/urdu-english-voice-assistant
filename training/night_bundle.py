"""Build a private laptop bundle with explicit file allowlist and no test rows."""
import json,zipfile,sys,os
from pathlib import Path
from common.paths import digest
from training.night_medium import MED,SHA
d=Path('data/local/overnight-v1')
public=d/'fleurs.json'
src=Path('data/public/fleurs/pcm16-v1/manifest.jsonl')
if digest(src)!='ffa0a85fa8378b747bb0ca487d1ec35358dbae96eca7126055bfc493cca302d2':raise ValueError('FLEURS source changed')
rows=[r for r in map(json.loads,src.read_text('utf8').splitlines()) if r['split'] in ('train','dev')]
public.write_text(json.dumps(rows,ensure_ascii=False,sort_keys=True),encoding='utf8')
print('FLEURS rows',len(rows))
if '--prepare' in sys.argv:exit()
dest=Path('artifacts/Awaaz-Laptop.zip')
files=['Laptop.ps1','NightCommon.ps1','OVERNIGHT.md','requirements/train-cuda.lock.txt','requirements/train.txt',
       'evaluation/__init__.py','evaluation/normalize_text.py','evaluation/asr/__init__.py','evaluation/asr/evaluate_asr.py',
       'common/__init__.py','common/paths.py','training/__init__.py','training/overnight.py','training/night_medium.py',
       'training/prepare_data.py','training/whisper_data.py','training/augment.py','training/night_compare.py']
with zipfile.ZipFile(dest.with_suffix('.part'),'w',allowZip64=True) as z:
    for p in files:z.write(p)
    for manifest in (d/'manifest.json',public):
        z.write(manifest)
        for r in json.loads(manifest.read_text('utf8')):
            assert r['split'] in ('train','dev')
            p=Path(r['audio_path'])
            assert p.resolve().is_relative_to(Path('data').resolve()) and p.suffix=='.wav'
            z.write(p)
    base=Path('models/training/openai--whisper-medium')/MED
    if (base/'READY').exists():
        assert digest(base/'model.safetensors')==SHA
        for p in base.iterdir():
            if p.suffix in ('.txt','.json','.safetensors') or p.name=='READY':z.write(p)
with zipfile.ZipFile(dest.with_suffix('.part')) as z:
    assert z.testzip() is None
    print('Verified',len(z.namelist()),'files')
os.replace(dest.with_suffix('.part'),dest)
print(dest,dest.stat().st_size,digest(dest))
