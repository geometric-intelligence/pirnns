"""Numerical checks for the scientific calculations used in the pilot."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_discrete_lyapunov

from run_pilot import covariance, quantities, P, N

root=Path(__file__).parent/'results'
data=json.loads((root/'dashboard_data.json').read_text())
assert len(data['runs'])==195
assert len({r['id'] for r in data['runs']})==195
assert all(r['excess_mse']>-1e-10 for r in data['runs'])
assert all(r['spectral_radius']<1 for r in data['runs'])
assert all(1-1e-8<=r['covariance_pr']<=N+1e-8 for r in data['runs'])
assert all(1-1e-8<=r['neuron_pr']<=N+1e-8 for r in data['runs'])
control=[r for r in data['runs'] if r['protocol']=='exact_bcl_coordinates']
assert max(abs(r['excess_mse']) for r in control)<1e-10
assert max(r['covariance_pr'] for r in control)<=3+1e-8
for protocol in ['free_population','from_scratch','exact_bcl_coordinates']:
    rows=[r for r in data['runs'] if r['protocol']==protocol]
    assert len(rows)==65
    for kind in ['activity_ratio','weight_l1']:
        for seed in range(5):
            sub=[r for r in rows if r['seed']==seed and r['penalty'] in [kind,'none']]
            assert len(sub)==(9 if kind=='activity_ratio' else 5)
saved=np.load(root/'from_scratch/models.npz')
A,B,C=[torch.tensor(saved[k][:1],requires_grad=True) for k in ['A','B','C']]
S=covariance(A,B)[0].detach().numpy()
reference=solve_discrete_lyapunov(A[0].detach().numpy(),(B[0].detach().numpy()*P.numpy())@B[0].detach().numpy().T)
assert np.max(abs(S-reference))<1e-8
# A directional derivative checks covariance, cross-covariance and penalty autograd.
loss,ratio,l1,_=quantities(A,B,C)
scalar=(loss+.003*ratio+.01*l1).sum()
grads=torch.autograd.grad(scalar,[A,B,C])
generator=torch.Generator().manual_seed(24)
direction=[torch.randn(v.shape,generator=generator) for v in [A,B,C]]
direction=[d/d.norm() for d in direction]
autodiff=sum((g*d).sum() for g,d in zip(grads,direction)).item()
def evaluate(sign):
    values=[v.detach()+sign*1e-7*d for v,d in zip([A,B,C],direction)]
    loss,ratio,l1,_=quantities(*values)
    return (loss+.003*ratio+.01*l1).sum().item()
finite=(evaluate(1)-evaluate(-1))/2e-7
assert abs(autodiff-finite)<1e-5*max(1,abs(autodiff)),(autodiff,finite)
# Held-out discrepancy must agree with the population calculation to Monte Carlo precision.
assert all(abs(r['heldout_bcl_discrepancy']-r['excess_mse'])<6*r['heldout_bcl_discrepancy_se']+1e-8 for r in data['runs'])
print(json.dumps(dict(runs=195,directional_autodiff=autodiff,directional_finite_difference=finite,covariance_error=float(np.max(abs(S-reference))),checks='passed'),indent=2))
