"""K2 feasibility: do the saved X001 / X002-B checkpoints leave room on entity-tracking pairs? Inference only. Run from the repository root with --group x001."""
import sys,itertools,random,json,torch
sys.path[:0]=['experiments/X001-tinystories','src']
from probe import load
from tokenizers import Tokenizer
tok=Tokenizer.from_file('data/tinystories/tokenizer.json')
one=lambda w:len(tok.encode(' '+w).ids)==1
N=[n for n in 'Tom Lily Ben Sam Mia Tim Anna Sue Max Lucy Jack Sara Amy Bob'.split() if one(n)]
O=[o for o in 'ball doll book cake hat car kite cup key coin toy drum'.split() if one(o)]
C=[c for c in 'box bag basket drawer bed chair car house'.split() if one(c)]
print(N,O,C)
F=['One day, they went to the park.','The sun was warm and the birds sang.','They sat under a big tree.','They talked and laughed for a long time.']
rng=random.Random(0); 
def item(t,k):
  a,b=rng.sample(N,2); x,y=rng.sample(O,2); c,d=rng.sample([q for q in C if q not in(x,y)],2); f=' '.join(rng.sample(F,k))
  s=f'Once upon a time, there were two friends, {a} and {b}. '
  if t=='own': g=lambda x,y:(s+f'{a} had a {x}. {b} had a {y}. {f} Then {a} played with the'); return g(x,y),g(y,x),x,y
  if t=='give':
    g=lambda p,q:(s+f'They found a {x}. {p} gave the {x} to {q}. {f} Now the {x} belonged to'); return g(b,a),g(a,b),a,b
  if t=='where':
    g=lambda c,d:(s+f'{a} put the {x} in the {c}. {b} put the {y} in the {d}. {f} Later, {a} wanted the {x}. The {x} was still in the'); return g(c,d),g(d,c),c,d
  if t=='move':
    g=lambda c,d:(s+f'{a} put the {x} in the {c}. {f} Then {b} took the {x} out of the {c} and put it in the {d}. Later, {a} wanted the {x}. The {x} was in the'); return g(c,d),g(d,c),d,c
items={(t,k):[item(t,k) for _ in range(300)] for t in('own','give','where','move') for k in(0,3)}
print({k[0]:v[0][0] for k,v in items.items() if k[1]==3})
tid=lambda w:tok.encode(' '+w).ids[0]
@torch.no_grad()
def lp(m,texts):
  ids=[tok.encode(t).ids for t in texts]; L=(max(map(len,ids))+31)//32*32
  z=torch.zeros(len(ids),L,dtype=torch.long)
  for i,v in enumerate(ids): z[i,:len(v)]=torch.tensor(v)
  g=torch.Generator(device='cuda').manual_seed(0)
  with torch.autocast('cuda',torch.bfloat16): y=m(z.cuda(),generator=g)
  return torch.stack([y[i,len(v)-1].float().log_softmax(-1) for i,v in enumerate(ids)]).cpu()
for r in('x001-s100','x002b-s100'):
  for st in(1000,3000,5000,10000):
    try: m,_=load(f'runs/{r}/step-{st:06d}.pt','cuda')
    except FileNotFoundError: continue
    out=[]
    for k,v in items.items():
      A=lp(m,[i[0] for i in v]); B=lp(m,[i[1] for i in v]); u=torch.tensor([tid(i[2]) for i in v]); w=torch.tensor([tid(i[3]) for i in v]); n=torch.arange(len(v))
      da=A[n,u]-A[n,w]; db=B[n,w]-B[n,u]
      mass=(A[n,u].exp()+A[n,w].exp()).mean()
      out.append(f"{k[0]}{k[1]}: pair {100*((da>0)&(db>0)).float().mean():.0f}% item {50*((da>0).float().mean()+(db>0).float().mean()):.0f}% margin {((da+db)/2).mean():+.2f} mass {mass:.2f}")
    print(r,st,' | '.join(out),flush=True)
