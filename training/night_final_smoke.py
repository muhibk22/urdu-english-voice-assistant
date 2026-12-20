"""Disposable end-to-end integration test using ONLY development audio."""
from training import night_final as t
from training import overnight as n
import tempfile,torch,sys,zipfile,time
from pathlib import Path
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)/'desktop'
    root.mkdir()
    n.root=root
    n.deadline=time.time()+240
    torch.set_num_threads(4)
    rows=n.READ(n.LOCAL)
    dev=[next(r for r in rows if r['split']=='dev' and r['language_group']==g) for g in ['mixed','en','ur']]
    train=[r for r in rows if r['split']=='train'][:2]
    n.load_data=lambda p:(train,dev)
    name=sys.argv[1]
    n.run(name,'A3',1,2)
    assert not (root/name/'test-result.json').exists()
    t.verify=lambda:dev
    t.finalize(root)
    record=n.READ(root/name/'test-result.json')
    assert record['count']==3 and record['step']==1
    print('GPU dev-only final scorer passed',record['method'])
    with zipfile.ZipFile(root.parent/'desktop-summary.zip') as z:
        assert 'test-results.md' in z.namelist()
        assert not any('private' in p or 'pred-' in p or p.endswith('.pt') for p in z.namelist())
    print('Safe summary passed')