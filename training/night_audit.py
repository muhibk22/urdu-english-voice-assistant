"""Reproduce self-collected dataset metrics and compare paired speakers from saved predictions only."""
from pathlib import Path
import json,collections,re,hashlib
import numpy as np
import jiwer
from common.paths import digest
from evaluation.normalize_text import normalize
from datetime import datetime
read=lambda p:json.loads(p.read_text('utf8'))
base=Path('runs/awaaz-night/desktop')
testfile=Path('data/local/held-out-test-v1/manifest.json')
trainfile=Path('data/local/overnight-v1/manifest.json')
rows=read(testfile)
local=read(trainfile)
assert len(rows)==519
for f in ('speaker_id','utterance_id','audio_sha256'):
    assert not {r[f] for r in rows}&{r[f] for r in local}
assert not {normalize(r['transcript']) for r in rows}&{normalize(r['transcript']) for r in local}
speakers=sorted(set(r['speaker_id'] for r in rows))
sp=np.array([speakers.index(r['speaker_id']) for r in rows])
ref=[normalize(r['transcript']) for r in rows]
words=np.array([len(t.split()) for t in ref])
masks={g:np.array([r['language_group']==g or g=='all' for r in rows]) for g in ('all','mixed','en','ur')}
print('Speaker counts',np.bincount(sp),'words',words.sum(), 'mixed words',words[masks['mixed']].sum())
errors={}
runs={}
for name in ('A3','A4','A3-LoRA','A5','A7'):
    folder=base/name
    result=read(folder/'test-result.json')
    configuration=read(folder/'config.json')
    best=read(folder/'best.json')
    logs=[read(p) for p in folder.glob('step-*.json')]
    assert best==min((l for l in logs if 'mixed' in l and l['step']),key=lambda l:(l['mixed'],l['macro'],l['step']))
    assert result['step']==best['step'] and digest(folder/best['file'])==result['checkpoint']==best['sha256']
    assert configuration['split_hash']==digest(trainfile) and digest(testfile)==result['test_hash']
    cache=folder/'test-private'/result['checkpoint']
    hyp=[normalize(t) for i in range(0,len(rows),16) for t in read(cache/f'{i:04d}.json')]
    assert len(hyp)==len(rows)
    pairs=[jiwer.process_words(a,b) for a,b in zip(ref,hyp)]
    e=errors[name]=np.array([x.substitutions+x.insertions+x.deletions for x in pairs])
    for g,mask in masks.items():
        prefix='' if g=='all' else g+'_'
        assert abs(result[prefix+'wer']-e[mask].sum()/words[mask].sum())<1e-9
        assert abs(result[prefix+'cer']-jiwer.cer([ref[i] for i in np.where(mask)[0]],[hyp[i] for i in np.where(mask)[0]]))<1e-9
    latin=hit=0
    for i in np.where(masks['mixed'])[0]:
        w=ref[i].split()
        latin+=sum(bool(re.search('[a-z]',x)) for x in w)
        for a in pairs[i].alignments[0]:
            if a.type=='equal':hit+=sum(bool(re.search('[a-z]',x)) for x in w[a.ref_start_idx:a.ref_end_idx])
    last=read(folder/'step-00939.json')
    secs=(datetime.fromisoformat(last['validated'])-datetime.fromisoformat(read(folder/'step-00000.json')['utc'])).total_seconds()
    runs[name]=dict(step=best['step'],dev_wer=best['wer'],dev_mixed=best['mixed'],test_wer=result['wer'],minutes=round(secs/60,1),exact=int((e==0).sum()),latin_matched=hit,latin_total=latin,edits={g:int(e[mask].sum()) for g,mask in masks.items()},edits_by_speaker=np.bincount(sp,e).tolist())
    print(name,runs[name])
rng=np.random.default_rng(42)
S=len(speakers)
counts=rng.multinomial(S,[1/S]*S,50000)
intervals={}
for a,b in [('A7','A5'),('A4','A3'),('A5','A4'),('A3','A3-LoRA'),('A5','A3-LoRA')]:
    for g,mask in masks.items():
        diff=np.bincount(sp[mask],(errors[a]-errors[b])[mask],minlength=S)
        denom=np.bincount(sp[mask],words[mask],minlength=S)
        boot=(counts@diff)/(counts@denom)*100
        key=f'{a} minus {b} {g}'
        intervals[key]=dict(pp=round(100*diff.sum()/denom.sum(),3),ci95=np.round(np.quantile(boot,[.025,.975]),3).tolist(),wins=int((diff<0).sum()),ties=int((diff==0).sum()),losses=int((diff>0).sum()))
        print(key,intervals[key])
(base.parent/'paired-desktop.json').write_text(json.dumps(dict(runs=runs,intervals=intervals),indent=2),'utf8')
