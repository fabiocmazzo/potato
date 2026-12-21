"""Values and paired order noise of every probe at 6M (docs/kindergarten/k1-pilot-6m.md, second batch). Descriptive. Run from the repository root."""
import json,statistics as st
P='runs/K1-pilot/pilot-6m/main-%s-M-i%d-o%d-lr0.0003/evals.jsonl'
R={(r,i,o):[json.loads(l) for l in open(P%(r,i,o))] for r,i,o in [('r05',1,1),('r05',2,2),('r05',3,3),('r05',1,2),('r05',2,3),('r05',3,1),('r01',1,1),('r01',2,2),('r01',3,3)]}
e=R['r05',1,1][-1]['probes']; print(e)
for k,ev in R.items():
  print(k,{p:next((x['mark'] for j,x in enumerate(ev) if all(y['probes'][p]['accuracy']>=.95 for y in ev[j:])),None) for p in('R','O','NF')},'O',[(x['mark'],round(100*x['probes']['O']['accuracy'],2)) for x in ev if x['mark'] in('D047','D050','D053')])
for p,v in e.items():
  if not isinstance(v,dict): continue
  for m,x0 in v.items():
    if not isinstance(x0,(int,float)): continue
    s=1 if m.endswith('pp') else 100
    f=lambda k,c=False:[s*x['probes'][p][m] for x in R[k] if (x['mark'][0]=='C' if c else x['mark']=='C020')]
    d=[f(('r05',i,b))[0]-f(('r05',i,i))[0] for i,b in((1,2),(2,3),(3,1))]
    dc=[st.mean(f(('r05',i,b),1))-st.mean(f(('r05',i,i),1)) for i,b in((1,2),(2,3),(3,1))]
    rm=lambda d:(sum(x*x for x in d)/3)**.5
    print(f"{p:11}{m:14}",[round(f(k)[0],1) for k in R],'pSD %.1f meanC %.1f'%(rm(d),rm(dc)))
