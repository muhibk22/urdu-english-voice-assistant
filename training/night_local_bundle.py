"""Build a handoff from explicit train/dev and isolated test entries, never from a recursive project copy."""
from pathlib import Path
import json,zipfile,hashlib,os
from common.paths import digest
d=Path('data/local/overnight-v1')
manifest=d/'manifest.json'
assert digest(manifest)=='b3b7855395617165d9f91322cfcdf2af32177ceee213cbec4dfdc938dc74e2ba'
rows=json.loads(manifest.read_text('utf8'))
assert len(rows)==2978
assert [sum(r['split']==s for r in rows) for s in ('train','dev')]==[2500,478]
test=Path('data/local/held-out-test-v1/manifest.json')
assert digest(test)=='561afab2ec96b648606fe2bc2cceeeacf14d1c79b5521e27a58bfd473d0cddd1'
held=json.loads(test.read_text('utf8'))
assert len(held)==519 and all(r['split']=='test' for r in held)
for key in ('audio_sha256','utterance_id','speaker_id'):
    assert not set(r[key] for r in held).intersection(r[key] for r in rows)
files=['training/night_final.py','Laptop.ps1','NightCommon.ps1','CLAUDE_HANDOFF.md','requirements/train-cuda.lock.txt','requirements/train.txt',
       'evaluation/__init__.py','evaluation/normalize_text.py','evaluation/asr/__init__.py','evaluation/asr/evaluate_asr.py',
       'common/__init__.py','common/paths.py','training/__init__.py','training/night_medium.py',
       'training/prepare_data.py','training/whisper_data.py','training/augment.py','training/night_compare.py',
       'scripts/data/download_fleurs.py','training/prepare_fleurs.py','training/fleurs_source.py','training/night_public.py']
src=json.loads(Path('data/public/fleurs/download_report.json').read_text('utf8'))
spec=dict(revision=src['revision'],files={r['file']:dict(bytes=r['bytes'],sha256=r['sha256']) for r in src['files'] if r['verified'] and r['file'].endswith(('train.tsv','dev.tsv','train.tar.gz','dev.tar.gz'))})
assert len(spec['files'])==8
runner=Path('training/overnight.py').read_text('utf8')
# Apply only to the new package. Leave code fingerprints of existing desktop and laptop runs intact.
assert runner.count("    path=PUBLIC if name=='F6' else LOCAL")==1 and runner.count('for source in [LOCAL,PUBLIC]')==1
runner=runner.replace("    path=PUBLIC if name=='F6' else LOCAL","""    path=PUBLIC if name=='F6' else LOCAL
    if name=='F6':
        from training.night_public import ensure
        ensure(check)
        check()""").replace('for source in [LOCAL,PUBLIC]', 'for source in ([LOCAL,PUBLIC] if PUBLIC.exists() else [LOCAL])')
compile(runner,'training/overnight.py','exec')
dest=Path('artifacts/Awaaz-Laptop-Final.zip')
tmp=dest.with_suffix('.part')
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for f in files:z.write(f)
    for f in ['scripts/__init__.py','scripts/data/__init__.py']:z.writestr(f,'')
    z.writestr('training/overnight.py',runner)
    z.writestr('training/public-sources.json',json.dumps(spec,indent=2))
    z.write(manifest)
    z.write(test)
    for r in held:
        p=Path(r['audio_path'])
        assert p.parent==test.parent/'audio' and p.suffix=='.wav' and digest(p)==r['audio_sha256']
        z.write(p)
    for r in rows:
        p=Path(r['audio_path'])
        assert p.parent==d/r['split'] and p.suffix=='.wav' and digest(p)==r['audio_sha256']
        z.write(p)
with zipfile.ZipFile(tmp) as z:
    assert not z.testzip()
    assert len(set(z.namelist()))==len(z.namelist())
    assert all('private' not in p.lower() and 'data/public/' not in p and not p.endswith('fleurs.json') for p in z.namelist())
    assert sum(p.endswith('.wav') for p in z.namelist())==3497
    for r in rows+held:assert hashlib.sha256(z.read(r['audio_path'])).hexdigest()==r['audio_sha256']
os.replace(tmp,dest)
print(dest,dest.stat().st_size,digest(dest))
