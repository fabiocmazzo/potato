"""K2 feasibility: speed of a slot-free Transformer at X001 scale (about 1 minute of GPU, nothing saved). Run from the repository root."""
import time,torch,torch.nn.functional as F,sys
sys.path[:0]=['experiments/K1-acquisition-order']
from model import GPT
torch.manual_seed(0); torch.backends.cuda.matmul.allow_tf32=True
m=GPT(4352,d=256,layers=6,heads=4,context=512).cuda(); print('params',sum(p.numel() for p in m.parameters()))
o=torch.optim.AdamW(m.parameters(),lr=1e-4,fused=True); r=torch.compile(m)
for i in range(140):
  if i==40: torch.cuda.synchronize(); t=time.time()
  x=torch.randint(0,4352,(64,513),device='cuda')
  with torch.autocast('cuda',torch.bfloat16): l=F.cross_entropy(r(x[:,:-1]).float().flatten(0,1),x[:,1:].flatten())
  o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); o.step()
torch.cuda.synchronize(); d=(time.time()-t)/100; print('s/step',d,'tok/s',64*512/d,'mem',torch.cuda.max_memory_allocated()/2**30)
