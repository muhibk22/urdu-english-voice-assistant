"""Post-queue evaluation. Test results are never inputs to the trainer."""
import csv,gc,hashlib,json,os,sys,zipfile
from pathlib import Path
import jiwer,torch
from training import overnight as n
from training.whisper_data import audio_features
from common.paths import digest,project_path
from evaluation.normalize_text import normalize

TEST=Path('data/local/held-out-test-v1/manifest.json')
TEST_HASH='561afab2ec96b648606fe2bc2cceeeacf14d1c79b5521e27a58bfd473d0cddd1'
TRAIN_HASH='b3b7855395617165d9f91322cfcdf2af32177ceee213cbec4dfdc938dc74e2ba'
TASKS={'desktop':['A3','A4','A5','A7','A3-LoRA','A6'],'laptop':['A5','A6']}

def require(ok,message):
    if not ok:raise ValueError(message)

def commit(path,data):
    if path.exists():require(n.READ(path)==data,'Frozen selection changed: '+str(path))
    else:n.write(path,data)

def freeze(root):
    selected=[]
    for name in TASKS[root.name]:
        folder=root/name
        if not (folder/'done.json').exists():continue
        conf=n.READ(folder/'config.json')
        best=n.READ(folder/'best.json')
        done=n.READ(folder/'done.json')
        require(conf['run']==name and conf['split_hash']==TRAIN_HASH and conf['test_used'] is False,'Wrong training setup')
        require(done==dict(best,stopped_at=done['stopped_at']),'Best and final selection disagree')
        logs=[n.READ(p) for p in folder.glob('step-*.json')]
        candidates=[l for l in logs if l['step']>0 and 'mixed' in l]
        require(candidates and min(candidates,key=n.rank)==best,'Selection does not match development ranking')
        require(best['file']==f"step-{best['step']:05d}.pt" and best['step']<=done['stopped_at'],'Bad selection')
        choice=dict(run=name,step=best['step'],file=best['file'],checkpoint=best['sha256'],source=conf['source'],
                    method=conf['method'],base=conf['base'],weights=conf['weights'],test_hash=TEST_HASH,
                    fingerprint=hashlib.sha256(json.dumps(conf,sort_keys=True).encode()).hexdigest(),
                    decoding='automatic greedy BF16 batch 1 max_new_tokens 128 v1')
        commit(folder/'test-selection.json',choice)
        selected.append(choice)
    return selected

def verify():
    require(digest(n.LOCAL)==TRAIN_HASH and digest(TEST)==TEST_HASH,'Frozen manifest mismatch')
    rows=n.READ(TEST)
    existing=n.READ(n.LOCAL)
    require(len(rows)==519 and all(r['split']=='test' for r in rows),'Unexpected test split')
    for k in ('utterance_id','speaker_id','audio_sha256'):
        values={r[k] for r in rows}
        require(not values.intersection(r[k] for r in existing),'Cross-split overlap '+k)
        if k!='speaker_id':require(len(values)==519,'Duplicate '+k)
    for r in rows:
        p=project_path(r['audio_path'])
        require(p.parent==(TEST.parent/'audio').resolve() and digest(p)==r['audio_sha256'],'Test audio mismatch')
    return rows

def score(rows,text):
    require(len(rows)==len(text),'Missing test predictions')
    groups={'all':list(range(len(rows)))}
    for key,levels in [('language_group',('mixed','ur','en')),('review_method',('individual','bulk'))]:
        for value in levels:groups[value]=[i for i,r in enumerate(rows) if r[key]==value]
    out={}
    for label,idx in groups.items():
        if not idx:continue
        refs=[normalize(rows[i]['transcript']) for i in idx]
        hyps=[normalize(text[i]) for i in idx]
        prefix='' if label=='all' else label+'_'
        out.update({prefix+'count':len(idx),prefix+'wer':jiwer.wer(refs,hyps),prefix+'cer':jiwer.cer(refs,hyps)})
    out['macro_wer']=sum(out[g+'_wer'] for g in ('mixed','ur','en'))/3
    return out

def infer(root,choice,rows):
    folder=root/choice['run']
    ck=folder/choice['file']
    base=project_path(choice['base'])
    require(digest(ck)==choice['checkpoint'] and digest(base/'model.safetensors')==choice['weights'],'Model digest mismatch')
    processor,model=n.model_for(base,choice['method'])
    obj=n.restore(model,ck)
    require(obj['step']==choice['step'] and obj['fingerprint']==choice['fingerprint'],'Checkpoint metadata mismatch')
    del obj
    model.eval()
    cache=folder/'test-private'/choice['checkpoint']
    cache.mkdir(parents=True,exist_ok=True)
    commit(cache/'selection.json',choice)
    predictions=[]
    for i in range(0,len(rows),16):
        if (root/'STOP').exists():raise n.Pause
        chunk=cache/f'{i:04d}.json'
        batch=rows[i:i+16]
        if not chunk.exists():
            part=[]
            for row in batch:
                # No transcript, language, speaker or prompt is passed to the decoder.
                x=audio_features(processor,n.read_wav(project_path(row['audio_path'])))
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    ids=model.generate(**{k:torch.as_tensor(v,device='cuda').unsqueeze(0) for k,v in x.items()},
                        language=None,task='transcribe',num_beams=1,max_new_tokens=128)
                part.append(processor.batch_decode(ids,skip_special_tokens=True)[0])
            n.write(chunk,part)
        part=n.READ(chunk)
        require(len(part)==len(batch),'Incomplete prediction block')
        predictions.extend(part)
        print(folder.name,'test',len(predictions),'/',len(rows),flush=True)
    return score(rows,predictions)

def publish(root,results):
    if not results:return
    columns=list(dict.fromkeys(k for r in results for k in r if k!='selection'))
    temp=root/'test-results.csv.part'
    with temp.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore')
        w.writeheader()
        w.writerows(results)
    os.replace(temp,root/'test-results.csv')
    lines=['# Awaaz held-out test results','','Percent error on 519 recordings. Checkpoints selected on development data only.',
           'Bulk approvals may contain unverified references. See CSV for group counts and separate review-method results.','',
           '| Run | Method | Step | Mixed WER | Urdu WER | English WER | Macro WER | WER | CER |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"| {r['run']} | {r['method']} | {r['step']} | "+' | '.join(f'{100*r[k]:.2f}' for k in
            ('mixed_wer','ur_wer','en_wer','macro_wer','wer','cer'))+' |')
    (root/'test-results.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    target=root.parent/(root.name+'-summary.zip')
    with zipfile.ZipFile(target.with_suffix('.part'),'w') as z:
        for pattern in ('results.md','checkpoints.csv','test-results.md','test-results.csv','launch.json','*/best.json',
                        '*/done.json','*/config.json','*/step-*.json','*/test-selection.json','*/test-result.json'):
            for p in root.glob(pattern):z.write(p,p.relative_to(root))
    os.replace(target.with_suffix('.part'),target)

def finalize(root):
    if (root/'STOP').exists():return
    selected=freeze(root)
    if not selected:
        print('No completed local runs to test.')
        return
    results=[]
    pending=[]
    for choice in selected:
        path=root/choice['run']/'test-result.json'
        if path.exists():
            result=n.READ(path)
            require(result['selection']==choice and result['count']==519,'Existing test score mismatch')
            results.append(result)
        else:pending.append(choice)
    publish(root,results)
    if not pending:
        print('All completed checkpoints already tested.')
        return
    rows=verify()
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'BF16 CUDA required')
    torch.set_num_threads(4)
    for choice in pending:
        if (root/'STOP').exists():raise n.Pause
        gc.collect()
        torch.cuda.empty_cache()
        metrics=infer(root,choice,rows)
        result=dict(run=choice['run'],method=choice['method'],step=choice['step'],selection=choice,
                    checkpoint=choice['checkpoint'],test_hash=TEST_HASH,utc=n.NOW(),gpu=torch.cuda.get_device_name(),
                    torch=str(torch.__version__),transformers=n.transformers.__version__,**metrics)
        n.write(root/choice['run']/'test-result.json',result)
        results.append(result)
        publish(root,results)
        print(choice['run'],'test WER',round(100*metrics['wer'],2),'%')

def main():
    machine=sys.argv[1]
    root=Path('runs/awaaz-night')/machine
    if '--check' in sys.argv:
        n.main()
        print('Verified held-out files without inference:',len(verify()))
        return
    try:
        if '--test-only' not in sys.argv:
            require(TEST.exists() and digest(TEST)==TEST_HASH,'Separate test manifest is missing or changed')
            try:n.main()
            except RuntimeError as e:
                if str(e).startswith('Incomplete jobs:'):
                    finalize(root)
                raise
            # A manual pause must not silently launch a new GPU workload.
            if (root/'STOP').exists():return
            if n.time.time()<n.deadline and not all((root/x/'done.json').exists() for x in TASKS[machine]):
                return
        finalize(root)
    except (n.Pause,KeyboardInterrupt):
        print('Final evaluation paused. Resume with -TestOnly after clearing STOP.')

if __name__=='__main__':main()