from training import overnight as n
import tempfile,sys
from pathlib import Path
import time,torch
with tempfile.TemporaryDirectory() as t:
    n.root=Path(t)
    n.deadline=time.time()+240
    torch.set_num_threads(4)
    train,dev=n.load_data(n.LOCAL)
    for rows in (train,dev):
        print(len(rows),n.collections.Counter(r['review_method'] for r in rows),n.collections.Counter(r['language_group'] for r in rows))
    print('Public',list(map(len,n.load_data(n.PUBLIC))))
    n.load_data=lambda p:(train[:9],[next(r for r in dev if r['language_group']==g) for g in ('ur','mixed','en')])
    original=n.evaluate
    def interrupt(folder,step,*args):
        if step==1:raise n.Pause
        return original(folder,step,*args)
    n.evaluate=interrupt
    name=sys.argv[1]
    parent='A3' if name=='A3-LoRA' else name
    assert all(n.method_for('A7',x)==n.method_for(x,x) for x in ['A3','A4','A5'])
    assert all(n.method_for(x,x)=='lora' for x in ['A5','F6','A6'])
    assert n.method_for('A3-LoRA','A3')=='lora'
    try:n.run(name,parent,1,2)
    except n.Pause:print('Simulated interruption')
    n.evaluate=original
    n.run(name,parent,1,2)
    print('Peak GB',torch.cuda.max_memory_allocated()/1e9)
    assert (n.root/name/'done.json').exists()
    print('Resume succeeded')