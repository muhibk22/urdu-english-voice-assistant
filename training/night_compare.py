"""Cross-machine comparison from synced summary directories."""
import csv,sys,json
from pathlib import Path
a,b=map(Path,sys.argv[1:3])
read=lambda p:json.loads(p.read_text('utf8'))
if read(a/'launch.json')['manifest']!=read(b/'launch.json')['manifest']:raise SystemExit('Different snapshots')
with open('runs/awaaz-night/comparison.csv','w',newline='') as f:
    w=csv.writer(f)
    fields=['step','mixed','en','ur','macro','wer','cer','seconds']
    w.writerow(['machine','run','parent','method','peak_lr','status',*fields])
    for label,root in [('desktop',a),('laptop',b)]:
        for p in sorted(root.glob('*/best.json')):
            conf=read(p.parent/'config.json')
            if conf['run']=='F6':continue
            row=read(p)
            status='complete' if (p.parent/'done.json').exists() else 'partial'
            print(label,p.parent.name,status,'step',row['step'],'mixed WER',round(100*row['mixed'],2))
            w.writerow([label,p.parent.name,conf['source'],conf.get('method','lora'),conf['lr'],status,*[row[k] for k in fields]])

# Keep held-out scores separate from development selection.
rows=[]
for label,root in [('desktop',a),('laptop',b)]:
    for p in sorted(root.glob('*/test-result.json')):
        r=read(p)
        best=read(p.parent/'best.json')
        if (r['run']!=p.parent.name or r['step']!=best['step'] or r['checkpoint']!=best['sha256']
            or r['count']!=519 or r['selection']!=read(p.parent/'test-selection.json')
            or r['test_hash']!='561afab2ec96b648606fe2bc2cceeeacf14d1c79b5521e27a58bfd473d0cddd1'):
            raise ValueError('Test report does not match selection')
        rows.append(dict(machine=label,**{k:v for k,v in r.items() if k!='selection'}))
if rows:
    with open('runs/awaaz-night/test-comparison.csv','w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print('Separate test report written for',len(rows),'completed runs.')

