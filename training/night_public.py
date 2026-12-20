"""Lazy, verified Google FLEURS train/dev preparation for laptop F6 only."""
import csv,json,os,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from common.paths import digest
from training.fleurs_source import REVISION,DATA
from training.prepare_fleurs import convert_clip,select_eligible
from scripts.data.download_fleurs import download,extract_audio

PUBLIC=Path('data/local/overnight-v1/fleurs.json')
EXPECTED='195125dc140a92b2bea2401a541ee14d41dda1696c682fd9981be693463ee6d9'
def ensure(check=lambda:None):
    if PUBLIC.exists():
        if digest(PUBLIC)!=EXPECTED:raise ValueError('Unexpected public manifest. Preserve this folder and inspect it.')
        return
    print('F6 needs Google FLEURS. Downloading only pinned Urdu and English train/dev sources.',flush=True)
    spec=json.loads(Path('training/public-sources.json').read_text('utf8'))
    assert spec['revision']==REVISION
    if shutil.disk_usage('.').free<10*1024**3:raise RuntimeError('Allow 10 GiB for public preparation.')
    sources=[]
    for lang in ('ur_pk','en_us'):
        for split in ('train','dev'):
            for tail in (f'{split}.tsv',f'audio/{split}.tar.gz'):
                name=f'data/{lang}/{tail}'
                s=spec['files'][name]
                sources.append(dict(rfilename=name,size=s['bytes'],lfs={'sha256':s['sha256']}))
    def fetch(item):
        check()
        download(item,REVISION)
    with ThreadPoolExecutor(2) as pool:list(pool.map(fetch,sources))
    references={}
    items=[]
    for lang in ('ur_pk','en_us'):
        for split in ('train','dev'):
            check()
            src=DATA/'source'/'data'/lang
            extract_audio(src/'audio'/(split+'.tar.gz'),lang,split)
            with (src/(split+'.tsv')).open('r',encoding='utf8',newline='') as f:
                for row in csv.reader(f,delimiter='\t',quoting=csv.QUOTE_NONE):
                    assert len(row)==7 and Path(row[1]).name==row[1]
                    references[lang,split,row[1]]=dict(sentence_id=row[0],transcript=row[2],num_samples=int(row[5]))
                    items.append(dict(language=lang,split=split,audio_path=str(DATA/'audio'/lang/split/row[1]),
                                      source_revision=REVISION,raw_transcription=row[2],upstream_sentence_id=row[0]))
    output=DATA/'pcm16-v1'
    def convert(item):
        check()
        target=output/'audio'/item['language']/item['split']/Path(item['audio_path']).name
        meta=target.with_suffix('.resume.json')
        if target.exists() and meta.exists():
            cached=json.loads(meta.read_text('utf8'))
            if digest(target)==cached['audio_sha256']:return cached
        if target.exists():
            raise ValueError('Incomplete conversion, move aside the unverified file before retrying: '+str(target))
        row=convert_clip(item,output,references)
        meta.write_text(json.dumps(row),'utf8')
        return row
    converted=[]
    with ThreadPoolExecutor(4) as pool:
        for row in pool.map(convert,items):
            converted.append(row)
            if len(converted)%500==0:print('Converted',len(converted),flush=True)
    rows,_=select_eligible(converted)
    tmp=PUBLIC.with_suffix('.part')
    tmp.write_text(json.dumps(rows,ensure_ascii=False,sort_keys=True),'utf8')
    if digest(tmp)!=EXPECTED:raise ValueError('Public data differs from desktop. Do not train F6.')
    os.replace(tmp,PUBLIC)
    print('Matched desktop public manifest:',len(rows),digest(PUBLIC))
if __name__=='__main__':ensure()
