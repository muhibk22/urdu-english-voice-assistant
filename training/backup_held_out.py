"""Archive held-out accepted WAVs only. No model imports, training or transcription."""
import json,hashlib,requests,threading,time,re,wave,zipfile,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from common.paths import digest
from evaluation.normalize_text import normalize

root=Path('data/local/held-out-test-v1')
local=Path('data/local/overnight-v1/manifest.json')
read=lambda p:json.loads(p.read_text('utf8'))
token=read(Path('data/local/outputs/admissions-voices-20/PRIVATE-cloudflare-access.json'))['admin']
session=threading.local()
def get(url):
    if not hasattr(session,'http'):session.http=requests.Session()
    for k in range(6):
        try:
            r=session.http.get('https://awaaz.awaaz-voice-study-pk.workers.dev/api/'+url,
                headers={'Authorization':'Bearer '+token},allow_redirects=False,timeout=35)
            if r.status_code==200:return r.content if url.startswith('audio') else r.json()
            if r.status_code in (401,403):raise ValueError('Access denied')
        except requests.RequestException:pass
        time.sleep(2**k)
    raise RuntimeError(url)
def snapshot():
    d=get('dashboard')
    speakers={s['id']:s for s in d['speakers']}
    rows=[]
    for pid in sorted(p['id'] for p in d['people'] if p['cohort']=='test'):
        assert re.fullmatch(r'P\d+',pid)
        response=get('person?id='+pid)
        for c in response['clips']:
            if c['state']!='accepted':continue
            card=response['cards'][c['num']]
            uid=card['id']
            assert re.fullmatch(r'P\d+-\d+',uid)
            speaker=speakers[c['speaker']]
            assert speaker['packet']==pid and speaker['consent'] and normalize(c['transcript'])
            rows.append(dict(split='test',packet=pid,num=c['num'],stamp=c['stamp'],utterance_id=uid,
                speaker_id=hashlib.sha256(c['speaker'].encode()).hexdigest()[:20],
                transcript=c['transcript'],language_group=card['lang'],duration_s=c['seconds'],
                audio_path=(root/'audio'/(uid+'.wav')).as_posix(),
                review_method='bulk' if c.get('bulk_accepted') else 'individual'))
    return rows
def fetch(row):
    p=Path(row['audio_path'])
    if not p.exists():
        data=get('audio?id='+row['packet']+'&n='+str(row['num']))
        assert len(data)==44+round(row['duration_s']*32000)
        tmp=p.with_suffix('.part')
        tmp.write_bytes(data)
        assert digest(tmp)==hashlib.sha256(data).hexdigest()
        tmp.replace(p)
    with wave.open(str(p)) as w:
        assert (w.getnchannels(),w.getframerate(),w.getsampwidth(),w.getnframes())==(1,16000,2,round(row['duration_s']*16000))
        assert len(w.readframes(w.getnframes()))==2*w.getnframes()
    return dict(**row,audio_sha256=digest(p))
def save(p,data):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(data,ensure_ascii=False,sort_keys=True),encoding='utf8')
    tmp.replace(p)
if __name__=='__main__':
    assert digest(local)=='b3b7855395617165d9f91322cfcdf2af32177ceee213cbec4dfdc938dc74e2ba'
    jobs=snapshot()
    assert len(jobs)==len(set(r['utterance_id'] for r in jobs))==519
    (root/'audio').mkdir(exist_ok=True,parents=True)
    plan=root/'snapshot.json'
    if plan.exists():assert read(plan)==jobs
    else:save(plan,jobs)
    rows=[]
    with ThreadPoolExecutor(8) as pool:
        for r in pool.map(fetch,jobs):
            rows.append(r)
            if len(rows)%100==0:print(len(rows))
    assert snapshot()==jobs
    other=read(local)
    for key in ['utterance_id','speaker_id','audio_sha256']:
        assert not ({r[key] for r in rows}&{r[key] for r in other}),key
    assert len({r['audio_sha256'] for r in rows})==519
    print('Normalized prompt overlap',len({normalize(r['transcript']) for r in rows}&{normalize(r['transcript']) for r in other}))
    dest=root/'manifest.json'
    if dest.exists():assert read(dest)==rows
    else:save(dest,rows)
    out=Path('artifacts/Awaaz-Held-Out-Test-519.zip')
    if not out.exists():
        tmp=out.with_suffix('.part')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            z.write(dest)
            for r in rows:z.write(r['audio_path'])
        with zipfile.ZipFile(tmp) as z:assert len(z.namelist())==520 and z.testzip() is None
        os.replace(tmp,out)
    print(len(rows),sum(r['duration_s'] for r in rows)/60,'minutes',out.stat().st_size,digest(out))
