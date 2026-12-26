"""Prespecified low-learning-rate finish to reduce constant-step Adam jitter."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from run_pilot import quantities, metrics

root = Path(sys.argv[1])
data = json.loads((root/'results.json').read_text())
if data['metadata'].get('polish_steps'):
    raise SystemExit('Already polished; refusing to change the saved run twice')
shutil.copy2(root/'results.json', root/'before_polish.json')
shutil.copy2(root/'models.npz', root/'before_polish_models.npz')
saved = np.load(root/'models.npz')
A,B,C = [torch.nn.Parameter(torch.tensor(saved[k])) for k in ['A','B','C']]
lam = torch.tensor([r['lambda_'] for r in data['runs']])
activity = torch.tensor([r['penalty']=='activity_ratio' for r in data['runs']])
opt = torch.optim.Adam([A,B,C],lr=1e-5)
offset = data['metadata']['steps']
for step in range(1001):
    excess,ratio,l1,S = quantities(A,B,C)
    if step%100==0:
        with torch.no_grad():
            energy=S.diagonal(dim1=-2,dim2=-1)
            pr=energy.sum(-1)**2/(S*S).sum((-1,-2))
            npr=energy.sum(-1)**2/(energy*energy).sum(-1)
            for i,r in enumerate(data['runs']):
                r['trace'].append(dict(step=offset+step,excess_mse=float(excess[i]),covariance_pr=float(pr[i]),neuron_pr=float(npr[i]),regularizer=float(ratio[i] if activity[i] else l1[i])))
    if step==1000: break
    opt.param_groups[0]['lr']=1e-5*(1-.9*step/1000)
    opt.zero_grad(); (excess+lam*torch.where(activity,ratio,l1)).sum().backward()
    with torch.no_grad():
        norm=sum((x.grad*x.grad).sum(tuple(range(1,x.ndim))) for x in [A,B,C]).sqrt().clamp_min(1e-12)
        for x in [A,B,C]:
            x.grad.mul_((1/norm).clamp_max(1).reshape(-1,*([1]*(x.ndim-1))))
    opt.step()
    with torch.no_grad():
        u,s,vh=torch.linalg.svd(A,full_matrices=False)
        A.copy_((u*s.clamp_max(.9995).unsqueeze(-2))@vh)
        for x in [B,C]:
            x.mul_((8/x.flatten(1).norm(dim=1).clamp_min(1e-12)).clamp_max(1).reshape(-1,1,1))
for i,r in enumerate(data['runs']): r.update(metrics(A[i],B[i],C[i]))
data['metadata'].update(polish_steps=1000,polish_lr=[1e-5,1e-6],total_steps=offset+1000)
np.savez_compressed(root/'models.npz',A=A.detach().numpy(),B=B.detach().numpy(),C=C.detach().numpy())
(root/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False))
print('POLISHED',root,flush=True)
