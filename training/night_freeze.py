"""Freeze one de-identified Awaaz train/dev snapshot. Run from project root."""
import concurrent.futures as cf
import hashlib, json, re, time, wave
from pathlib import Path
import requests
from common.paths import digest
from evaluation.normalize_text import normalize

root=Path('data/local/overnight-v1')
root.mkdir(parents=True,exist_ok=True)
def save(p,data):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(data,ensure_ascii=False,sort_keys=True),encoding='utf8')
    tmp.replace(p)
def get(path):
    for i in range(6):
        try:
            r=requests.get('https://awaaz.awaaz-voice-study-pk.workers.dev/api/'+path,
                           headers={'Authorization':'Bearer '+admin},allow_redirects=False,timeout=35)
            if r.status_code==200:
                return r.content if path.startswith('audio') else r.json()
            if r.status_code in (401,403): raise ValueError('Check Awaaz credentials')
        except requests.RequestException:
            pass
        time.sleep(2**i)
    raise RuntimeError('Could not fetch '+path)
def freeze():
    d=get('dashboard')
    people={p['id']:p['cohort'] for p in d['people']}
    speakers={s['id']:s for s in d['speakers']}
    jobs=[]
    for pid,split in sorted(people.items()):
        if split not in ('train','dev'):continue
        data=get('person?id='+pid)
        for c in data['clips']:
            if c['state']!='accepted':continue
            speaker=speakers[c['speaker']]
            assert speaker['consent'] and speaker['packet']==pid
            card=data['cards'][c['num']]
            uid=card['id']
            assert re.fullmatch(r'P\d+-\d+',uid),uid
            text=c['transcript'].strip()
            assert normalize(text)
            lang=card['lang']
            assert lang in ('ur','en','mixed')
            first=re.search('[a-zA-Z\u0621-\u06ff]',text)
            label=lang if lang!='mixed' else ('en' if first and first[0].isascii() else 'ur')
            jobs.append(dict(packet=pid,num=c['num'],stamp=c['stamp'],utterance_id=uid,
              speaker_id=hashlib.sha256(c['speaker'].encode()).hexdigest()[:20],
              split=split,language_group=lang,label_language=label,transcript=text,
              duration_s=c['seconds'],review_method='bulk' if c.get('bulk_accepted') else 'individual',
              audio_path=(root/split/(uid+'.wav')).as_posix()))
    assert len({r['utterance_id'] for r in jobs})==len(jobs)
    save(root/'jobs.json',jobs)
def download(j):
    p=Path(j['audio_path'])
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        data=get('audio?id='+j['packet']+'&n='+str(j['num']))
        assert len(data)==44+round(32000*j['duration_s'])
        tmp=p.with_suffix('.part')
        tmp.write_bytes(data)
        tmp.replace(p)
    with wave.open(str(p)) as w:
        assert (w.getnchannels(),w.getframerate(),w.getsampwidth())==(1,16000,2)
        assert w.getnframes()==round(j['duration_s']*16000) and 16000<=w.getnframes()<=480000
    return {**j,'audio_sha256':digest(p)}
if __name__=='__main__':
    dest=root/'manifest.json'
    if dest.exists():
        print('Already frozen',digest(dest))
        exit()
    admin=json.loads(Path('data/local/outputs/admissions-voices-20/PRIVATE-cloudflare-access.json').read_text())['admin']
    if not (root/'jobs.json').exists():freeze()
    jobs=json.loads((root/'jobs.json').read_text('utf8'))
    print('Downloading',len(jobs),'accepted clips')
    with cf.ThreadPoolExecutor(8) as pool:
        rows=[]
        for row in pool.map(download,jobs):
            rows.append(row)
            if len(rows)%100==0:print(len(rows),flush=True)
    latest={(c['person'],c['num']):c for c in get('dashboard')['clips']}
    assert all(latest[r['packet'],r['num']]['stamp']==r['stamp'] and latest[r['packet'],r['num']]['state']=='accepted' for r in rows),'Takes changed during freeze'
    assert len(set(r['audio_sha256'] for r in rows))==len(rows),'Duplicate audio'
    for f in (lambda r:r['speaker_id'],lambda r:normalize(r['transcript'])):
        a,b=({f(r) for r in rows if r['split']==s} for s in ('train','dev'))
        assert a and b and not a&b,'Split overlap'
    save(dest,rows)
    print('Frozen',digest(dest))