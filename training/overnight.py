"""Awaaz overnight experiment. All outputs private, no test inference."""
import argparse, collections, csv, gc, hashlib, json, math, os, random, shutil, time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from torch import nn
import transformers, jiwer
from transformers import WhisperForConditionalGeneration,WhisperProcessor
from common.paths import digest,project_path
from evaluation.normalize_text import normalize
from training.whisper_data import SpeechDataset,SpeechCollator,generation_policy
from training.night_medium import medium,SHA
from training.augment import augment
from training.prepare_data import read_wav

LOCAL=Path('data/local/overnight-v1/manifest.json')
PUBLIC=Path('data/local/overnight-v1/fleurs.json')
SMALL=Path('models/training/openai--whisper-small/973afd24965f72e36ca33b3055d56a652f456b4d')
FINE=Path('checkpoints/fleurs-a1-clean-run-003/selected')
READ=lambda p:json.loads(p.read_text('utf8'))
NOW=lambda:datetime.now(timezone.utc).isoformat()
def write(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    os.replace(tmp,p)

def load_data(path):
    data=READ(path)
    splits={s:[r for r in data if r['split']==s] for s in ('train','dev')}
    if not all(splits.values()) or len(data)!=sum(map(len,splits.values())):raise ValueError('Bad splits')
    seen=set()
    for r in data:
        h=r['audio_sha256']
        if (path==LOCAL and h in seen) or digest(project_path(r['audio_path']))!=h:raise ValueError('Changed/duplicate audio')
        seen.add(h)
    if path==LOCAL:
        for key in ['speaker_id','utterance_id']:
            a,b=({r[key] for r in rows} for rows in splits.values())
            if a&b:raise ValueError('Leakage '+key)
    return splits['train'],splits['dev']

class Adapter(nn.Module):
    def __init__(self,layer):
        super().__init__()
        self.base=layer
        self.down=nn.Linear(layer.in_features,16,bias=False)
        self.up=nn.Linear(16,layer.out_features,bias=False)
        nn.init.zeros_(self.up.weight)
    def forward(self,x):
        return self.base(x)+2*self.up(self.down(x)).to(x.dtype)

def method_for(name,parent):
    if name in ('A3','A4') or (name=='A7' and parent in ('A3','A4')):
        return 'full'
    return 'lora'

def model_for(base,method='lora'):
    if method not in ('full','lora'):raise ValueError('Unknown tuning method')
    torch.manual_seed(42)
    processor=WhisperProcessor.from_pretrained(base,local_files_only=True)
    model=WhisperForConditionalGeneration.from_pretrained(base,local_files_only=True,dtype=torch.float32 if method=='full' else torch.bfloat16,attn_implementation='sdpa')
    model.night_method=method
    if method=='lora':
        model.requires_grad_(False)
        for name,module in list(model.named_modules()):
            if name.endswith(('.q_proj','.v_proj')):
                parent,attr=name.rsplit('.',1)
                setattr(model.get_submodule(parent),attr,Adapter(module))
    model.config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    generation_policy(model,128)
    model.cuda()
    return processor,model

def params(model):
    return {n:p for n,p in model.named_parameters() if p.requires_grad}
def restore(model,path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck.get('method','lora')!=model.night_method:raise ValueError('Wrong tuning method')
    if model.night_method=='full':
        model.load_state_dict(ck['model'],strict=True)
    else:
        if params(model).keys()!=ck['adapter'].keys():raise ValueError('Adapter mismatch')
        with torch.no_grad():
            for n,p in params(model).items():p.copy_(ck['adapter'][n])
    return ck

def checkpoint(folder,model,opt,step,state):
    p=folder/f'step-{step:05d}.pt'
    tmp=folder/'writing.tmp'
    with tmp.open('wb') as f:
        payload={'model':model.state_dict()} if model.night_method=='full' else {'adapter':params(model)}
        torch.save(dict(**payload,method=model.night_method,
                        optimizer=opt.state_dict(),step=step,fingerprint=state['fingerprint']),f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,p)
    log=dict(step=step,method=model.night_method,utc=NOW(),sha256=digest(p),file=p.name,lr=opt.param_groups[0]['lr'],
             loss=state.get('loss'),seconds=state['seconds'])
    write(p.with_suffix('.json'),log)
    print('Saved',p,flush=True)
    return p

def checkpoints(folder):
    return sorted(p.with_suffix('.pt') for p in folder.glob('step-*.json') if p.with_suffix('.pt').exists())

def report(root):
    rows=[]
    for p in sorted(root.glob('*/step-*.json')):
        d=READ(p)
        rows.append(dict(run=p.parent.name,**d,retained=p.with_suffix('.pt').exists()))
    if not rows:return
    tmp=root/'checkpoints.tmp'
    with tmp.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    try:os.replace(tmp,root/'checkpoints.csv')
    except PermissionError:print('Close checkpoints.csv to refresh')
    lines=['# Overnight development results','', 'WER and CER in percent. Lower is better. Step zero is the baseline. No test inference.','',
           '| Run | Method | Step | Mixed WER | English WER | Urdu WER | Macro WER | Overall WER | CER |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if 'wer' in r:
            lines.append('| '+r['run']+' | '+r.get('method','lora')+' | '+str(r['step'])+' | '+' | '.join(f'{100*r[k]:.2f}' if k in r else '—' for k in ('mixed','en','ur','macro','wer','cer'))+' |')
    (root/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

    export_summary(root)

class Pause(Exception):pass
def check():
    if time.time()>=deadline or (root/'STOP').exists():raise Pause

def evaluate(folder,step,model,processor,dev,collate,batch):
    model.eval()
    cache=folder/f'pred-{step:05d}'
    cache.mkdir(exist_ok=True)
    predictions=[]
    data=SpeechDataset(dev,processor)
    for i in range(0,len(dev),16):
        check()
        p=cache/f'{i}.json'
        if not p.exists():
            part=[]
            for j in range(i,min(i+16,len(dev)),batch):
                end=min(j+batch,i+16,len(dev))
                x=collate([data[k] for k in range(j,end)])
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    ids=model.generate(input_features=x['input_features'].cuda(),attention_mask=x['attention_mask'].cuda(),
                                       language=None,task='transcribe',num_beams=1,max_new_tokens=128)
                part.extend(processor.batch_decode(ids,skip_special_tokens=True))
            write(p,part)
        predictions.extend(READ(p))
        if i%64==0:print(folder.name,'dev',step,len(predictions),'/',len(dev))
    assert len(predictions)==len(dev)
    def scores(group=None):
        pairs=[(normalize(r['transcript']),normalize(t)) for r,t in zip(dev,predictions) if not group or r['language_group']==group]
        if not pairs:return None
        a,b=map(list,zip(*pairs))
        return jiwer.wer(a,b),jiwer.cer(a,b)
    w,c=scores()
    metrics=dict(wer=w,cer=c)
    for group in ['ur','en','mixed']:
        result=scores(group)
        if result:metrics[group],metrics['cer_'+group]=result
    metrics['macro']=float(np.mean([metrics[g] for g in ('ur','en','mixed') if g in metrics]))
    for method in ('individual','bulk'):
        pairs=[(normalize(r['transcript']),normalize(t)) for r,t in zip(dev,predictions) if r.get('review_method')==method]
        if pairs:
            a,b=map(list,zip(*pairs))
            metrics[method+'_wer']=jiwer.wer(a,b)
    return metrics

def rank(d):
    return (d.get('mixed',d['wer']),d['macro'],d['step'])

def augmented(rows):
    out=[]
    for r in rows:
        seed=int(r['audio_sha256'][:12],16)^42
        p=Path('data/local/overnight-v1/aug')/(r['audio_sha256']+'.wav')
        if not p.exists():
            import wave
            check()
            a,_=augment(read_wav(project_path(r['audio_path'])),np.random.default_rng(seed))
            p.parent.mkdir(exist_ok=True)
            with wave.open(str(p.with_suffix('.tmp')),'wb') as f:
                f.setparams((1,2,16000,0,'NONE','not compressed'))
                f.writeframes((a.clip(-1,1)*32767).astype('<i2').tobytes())
            os.replace(p.with_suffix('.tmp'),p)
        out.append({**r,'audio_path':p.as_posix()})
    return out

def run(name,parent,epochs,batch):
    folder=root/name
    method=method_for(name,parent)
    print('Stage',name,'source',parent,'tuning',method)
    if (folder/'config.json').exists() and READ(folder/'config.json').get('method','lora')!=method:
        raise RuntimeError('Different tuning method already saved here. Preserve that folder separately.')
    if (folder/'done.json').exists():
        print(name,'already complete')
        return
    check()
    folder.mkdir(exist_ok=True)
    path=PUBLIC if name=='F6' else LOCAL
    train,dev=load_data(path)
    if name=='A7':train=augmented(train)
    base=SMALL if parent in ('A3','A3-LoRA') else FINE if parent=='A4' else medium()
    basehash=digest(base/'model.safetensors')
    if base not in (SMALL,FINE) and basehash!=SHA:raise ValueError('Wrong Medium weights')
    init=None
    if parent=='A6':
        init=root/'F6'/READ(root/'F6/done.json')['file']
        if digest(init)!=READ(init.with_suffix('.json'))['sha256']:raise ValueError('F6 checksum')
    size=math.ceil(len(train)/8)
    total=epochs*size
    evals={e*size+d for e in range(epochs) for d in ((size+1)//2,size)}
    full=method=='full'
    if full and shutil.disk_usage(folder).free<12*1024**3:
        raise RuntimeError('Free at least 12 GiB for rolling full-model checkpoints')
    config=dict(run=name,source=parent,method=method,base=base.as_posix(),weights=basehash,init=digest(init) if init else None,
                seed=42,epochs=epochs,training=len(train),development=len(dev),test_used=False,
                split_hash=digest(path),torch=str(torch.__version__),transformers=transformers.__version__,
                batch=1,accumulation=8,rank=None if full else 16,alpha=None if full else 32,
                modules=[] if full else ['q_proj','v_proj'],lr=1e-5 if full else 1e-4,
                weight_dtype='float32' if full else 'bf16_base_fp32_adapters',
                eval_steps=sorted(evals),max_new_tokens=128,patience=3,precision='bf16',
                update_interval=50,algorithm=digest(Path(__file__)),augmentation=name=='A7')
    fp=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    if (folder/'config.json').exists() and READ(folder/'config.json')!=config:raise ValueError('Resume configuration mismatch')
    write(folder/'config.json',config)
    processor,model=model_for(base,method)
    print('Trainable parameters',sum(p.numel() for p in params(model).values()),'peak LR',config['lr'])
    collate=SpeechCollator(processor,model.config.decoder_start_token_id)
    opt=torch.optim.AdamW(params(model).values(),lr=config['lr'],weight_decay=0.01)
    state=dict(fingerprint=fp,seconds=0)
    step=0
    if init:restore(model,init)
    found=checkpoints(folder)
    if found:
        p=found[-1]
        log=READ(p.with_suffix('.json'))
        if digest(p)!=log['sha256']:raise ValueError('Damaged checkpoint '+str(p))
        obj=restore(model,p)
        if obj['fingerprint']!=fp:raise ValueError('Incompatible checkpoint')
        opt.load_state_dict(obj['optimizer'])
        step=obj['step']
        state.update(seconds=log['seconds'],loss=log['loss'])
        del obj
        print('Resumed',name,step)
    data=SpeechDataset(train,processor)
    order=[]
    for epoch in range(epochs):
        ids=list(range(len(train)))
        random.Random(42+epoch).shuffle(ids)
        order.extend(ids[i:i+8] for i in range(0,len(ids),8))
    start=time.monotonic()
    elapsed=state['seconds']
    def tick():
        state['seconds']=elapsed+time.monotonic()-start
    def persist():
        tick()
        return checkpoint(folder,model,opt,step,state)
    if not found:p=persist()
    print(name,'GPU',torch.cuda.get_device_name(),'steps',total,'start',step)
    while True:
        if step==0 or step in evals:
            meta=p.with_suffix('.json')
            record=READ(meta)
            if 'wer' not in record:
                print(name,'baseline' if step==0 else 'validation',step)
                metrics=evaluate(folder,step,model,processor,dev,collate,batch)
                tick()
                record.update(metrics,seconds=state['seconds'],validated=NOW())
                write(meta,record)
                print('dev',metrics)
                report(root)
            evaluated=[READ(q) for q in sorted(folder.glob('step-*.json'))]
            evaluated=[d for d in evaluated if 'wer' in d and 0<d['step']<=step]
            if evaluated:
                best=min(evaluated,key=rank)
                write(folder/'best.json',best)
                report(root)
                if step==total or len(evaluated)-1-evaluated.index(best)>=3:
                    for old in checkpoints(folder)[:-2]:
                        if old.name!=best['file']:old.unlink()
                    write(folder/'done.json',dict(**best,stopped_at=step))
                    report(root)
                    return
        if step%50==0 or step in evals:
            keep=READ(folder/'best.json')['file'] if (folder/'best.json').exists() else None
            for old in checkpoints(folder)[:-2]:
                if old.name!=keep:old.unlink()
            report(root)
        if time.time()>=deadline or (root/'STOP').exists():
            if step!=READ(p.with_suffix('.json'))['step']:persist()
            raise Pause
        model.train()
        torch.manual_seed(42+step)
        lr=config['lr']*min(1,(step+1)/10,(total-step)/max(1,total-10))
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        loss_sum=0
        for idx in order[step]:
            features={k:v.cuda() for k,v in collate([data[idx]]).items()}
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=model(**features).loss/len(order[step])
            loss.backward()
            loss_sum+=loss.detach()
        torch.nn.utils.clip_grad_norm_(params(model).values(),1,error_if_nonfinite=True)
        opt.step()
        step+=1
        state['loss']=float(loss_sum)
        if step%10==0 or step==1:
            print(name,step,'/',total,'loss',round(state['loss'],4),'lr',f'{lr:.2g}')
        if step%50==0 or step in evals:p=persist()

def export_summary(root):
    import zipfile
    destination=root.parent/(root.name+'-summary.zip')
    with zipfile.ZipFile(destination.with_suffix('.part'),'w') as bundle:
        for pattern in ('results.md','checkpoints.csv','*.json','*/*.json'):
            for path in root.glob(pattern):
                if path.name.endswith('-error.json'):continue
                bundle.write(path,path.relative_to(root))
    os.replace(destination.with_suffix('.part'),destination)

def main():
    global root,deadline
    parser=argparse.ArgumentParser()
    parser.add_argument('machine',choices=['desktop','laptop'])
    parser.add_argument('--hours',type=float,default=8)
    parser.add_argument('--epochs',type=int,choices=range(1,6),default=3)
    parser.add_argument('--batch',type=int,choices=[1,2,4],default=2)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    deadline=time.time()+args.hours*3600
    root=Path('runs/awaaz-night')/args.machine
    root.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 CUDA GPU required')
    if int(os.environ.get('WORLD_SIZE','1'))!=1:raise RuntimeError('Use one GPU per launcher')
    torch.set_num_threads(4)
    hardware=dict(gpu=torch.cuda.get_device_name(),memory=torch.cuda.get_device_properties(0).total_memory,
                  cuda=torch.version.cuda,manifest=digest(LOCAL),utc=NOW(),args=vars(args))
    print(hardware)
    if not args.check:write(root/'launch.json',hardware)
    if not LOCAL.exists():raise RuntimeError('Missing frozen local dataset')
    if hardware['manifest']!='b3b7855395617165d9f91322cfcdf2af32177ceee213cbec4dfdc938dc74e2ba':raise ValueError('Different frozen data')
    if args.check:
        for source in [LOCAL,PUBLIC]:print(source,[len(s) for s in load_data(source)])
        if args.machine=='desktop':
            for path in [SMALL,FINE]:print(path,digest(path/'model.safetensors'))
        if args.machine=='laptop':
            if digest(medium()/'model.safetensors')!=SHA:raise ValueError('Medium hash')
            print('Medium verified')
        return
    if (root/'STOP').exists():raise RuntimeError('Remove the STOP file before resuming.')
    if args.hours<=0:raise ValueError('Positive runtime required')
    tasks=['A3','A4','A5','A7','A3-LoRA','F6','A6'] if args.machine=='desktop' else ['A5','F6','A6']
    errors=[]
    try:
        for name in tasks:
            check()
            parent='A3' if name=='A3-LoRA' else name
            if name=='A7':
                choices=[m for m in ['A3','A4','A5'] if (root/m/'done.json').exists()]
                if not choices:continue
                parent=READ(root/name/'config.json')['source'] if (root/name/'config.json').exists() else min(choices,key=lambda m:rank(READ(root/m/'done.json')))
                print('A7 matching',parent)
            if name=='A6' and not (root/'F6/done.json').exists():continue
            for batch in [args.batch,1] if args.batch!=1 else [1]:
                failed=False
                try:
                    run(name,parent,args.epochs,batch)
                except (Pause,KeyboardInterrupt):raise
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    if isinstance(exc,torch.cuda.OutOfMemoryError) and batch>1:
                        failed=True
                        print('Retrying with development batch 1')
                    else:
                        errors.append(name)
                        write(root/(name+'-error.json'),dict(utc=NOW(),error=str(exc)))
                gc.collect()
                torch.cuda.empty_cache()
                if not failed:break
    except (Pause,KeyboardInterrupt):
        print('Paused. Rerun the same launcher to resume.')
    finally:
        report(root)
    if errors:raise RuntimeError('Incomplete jobs: '+str(errors))

if __name__=='__main__':main()
