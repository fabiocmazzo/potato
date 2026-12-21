"""XE and XI by kind and action at C = 20%, nine 6M runs (docs/kindergarten/k1-pilot-6m.md, second batch). Descriptive. Run from the repository root."""
import json,numpy as np
rows=[json.loads(l) for l in open('data/K1/pilot-6m/probes.jsonl')]
runs=[('r05',1,1),('r05',2,2),('r05',3,3),('r05',1,2),('r05',2,3),('r05',3,1),('r01',1,1),('r01',2,2),('r01',3,3)]
P={r:np.load('runs/K1-pilot/pilot-6m/main-%s-M-i%d-o%d-lr0.0003/C020.probes.npz'%r) for r in runs}
t=np.array([r['type'] for r in rows]); print(len(rows),P[runs[0]]['p'].shape)
x=t=='XE'; assert abs(100*(P[runs[0]]['p'][x]-P[runs[0]]['p_twin'][x]).mean()-51.484)<.1
key=np.array([r['target_kind']+'/'+r['action'] for r in rows]); var=np.array([str(r['variant']) for r in rows])
def line(n,m):
  e=[100*(P[r]['p'][m]-P[r]['p_twin'][m]).mean() for r in runs]; tw=[100*P[r]['p_twin'][m].mean() for r in runs]
  d=[e[3]-e[0],e[4]-e[1],e[5]-e[2]]
  print(f'{n:16} n={m.sum():4} effect',[round(v) for v in e],'twin',[round(v) for v in tw],'pSD %.1f'%((sum(v*v for v in d)/3)**.5))
for k in sorted(set(key[x])): line(k,x&(key==k))
for v in sorted(set(var[x])): line('variant '+v,x&(var==v))
for k in ('a','b'): line('XI '+k,(t=='XI')&(var==k))
for k in sorted(set(key[t=='XI'])): line('XI '+k,(t=='XI')&(key==k))
