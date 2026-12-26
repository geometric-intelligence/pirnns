"""Optimize exact-BCL coordinate controls and independently validate the pilot."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_discrete_lyapunov

from run_pilot import N, P, POLES, ALPHA, BASE, CONDITIONS, covariance, metrics

ROOT = Path(__file__).parent/'results'


def main():
    start = time.time()
    labels = [(s,k,l) for s in range(5) for k,l in CONDITIONS]
    initial = []
    for seed,_,_ in labels:
        initial.append(np.linalg.qr(np.random.default_rng(seed).normal(size=(N,N)))[0])
    T0 = torch.tensor(np.array(initial))
    T = torch.nn.Parameter(T0.clone())
    poles = torch.cat([POLES,torch.linspace(.25,.85,N-3)])
    S0 = torch.diag(torch.cat([1/(2-P),torch.zeros(N-3)]))
    E = torch.eye(N)[:,:3]
    lam = torch.tensor([l for _,_,l in labels])
    activity = torch.tensor([k=='activity_ratio' for _,k,_ in labels])
    opt = torch.optim.Adam([T],lr=.003)
    traces = [[] for _ in labels]
    for step in range(1201):
        inv = torch.linalg.inv(T)
        A = (T*poles)@inv
        S = T@S0@T.mT
        rms = S.diagonal(dim1=-2,dim2=-1).clamp_min(1e-16).sqrt()
        ratio = rms.sum(-1)/(N**.5*rms.norm(dim=-1))
        l1 = ((A-(1-ALPHA)*torch.eye(N))/ALPHA).abs().mean((-1,-2))
        anchor = .01*((T-T0)**2).sum((-1,-2))/N
        objective = anchor + lam*torch.where(activity,ratio,l1)
        if step%50==0:
            with torch.no_grad():
                energy=S.diagonal(dim1=-2,dim2=-1)
                pr=energy.sum(-1)**2/(S*S).sum((-1,-2))
                npr=energy.sum(-1)**2/(energy**2).sum(-1)
                for i in range(len(labels)):
                    traces[i].append(dict(step=step,excess_mse=0.,covariance_pr=float(pr[i]),neuron_pr=float(npr[i]),regularizer=float(ratio[i] if activity[i] else l1[i])))
        if step==1200: break
        opt.zero_grad(); objective.sum().backward(); opt.step()
        with torch.no_grad():
            u,s,vh=torch.linalg.svd(T,full_matrices=False)
            T.copy_((u*s.clamp(.25,4).unsqueeze(-2))@vh)
    with torch.no_grad():
        inv=torch.linalg.inv(T); A=(T*poles)@inv; B=T@E; C=E.T@inv
    rows=[]
    for i,(seed,kind,l) in enumerate(labels):
        row=dict(id=f'exact_{kind}_{l:g}_s{seed}',seed=seed,penalty=kind,lambda_=l,protocol='exact_bcl_coordinates',trace=traces[i])
        row.update(metrics(A[i],B[i],C[i])); rows.append(row)
    np.savez_compressed(ROOT/'control_models.npz',A=A.numpy(),B=B.numpy(),C=C.numpy())
    (ROOT/'controls.json').write_text(json.dumps(dict(metadata=dict(steps=1200,learning_rate=.003,coordinate_singular_bounds=[.25,4],anchor_coefficient=.01,runtime_seconds=time.time()-start),runs=rows),indent=2,allow_nan=False))
    print('SAVED exact coordinate controls',time.time()-start,flush=True)

    # Check finite-series covariance against an independent Lyapunov solver.
    data=json.loads((ROOT/'results.json').read_text())
    free=np.load(ROOT/'models.npz')
    errors=[]
    for i in [0,4,8,12,26,64]:
        ac,bc=free['A'][i],free['B'][i]
        exact=solve_discrete_lyapunov(ac,(bc*P.numpy())@bc.T)
        approximate=covariance(torch.tensor(ac[None]),torch.tensor(bc[None]))[0].numpy()
        errors.append(float(np.max(abs(exact-approximate))))
    assert max(errors)<1e-8,errors
    # Shared stationary-input simulation, independent of the population-loss code.
    scratch_data=json.loads((ROOT/'from_scratch/results.json').read_text()) if (ROOT/'from_scratch/results.json').exists() else None
    scratch=np.load(ROOT/'from_scratch/models.npz') if scratch_data else None
    allrows=data['runs']+rows+(scratch_data['runs'] if scratch_data else [])
    arrays={k:np.concatenate([free[k],v.numpy()]+([scratch[k]] if scratch_data else [])) for k,v in [('A',A),('B',B),('C',C)]}
    rng=np.random.default_rng(20261121)
    batch=96; burn=2400; horizon=6000
    hidden=np.zeros((len(allrows),batch,N)); bcl=np.zeros((batch,3))
    memory=rng.choice([-1.,1.],size=(batch,3))
    mse=np.zeros((len(allrows),batch)); discrepancy=mse.copy(); baseline=np.zeros(batch)
    for step in range(burn+horizon):
        pulse=rng.random((batch,3))<P.numpy()
        x=pulse*rng.choice([-1.,1.],size=(batch,3))
        memory=np.where(pulse,x,memory)
        bcl=bcl*POLES.numpy()+x
        hidden=hidden@arrays['A'].transpose(0,2,1)+x@arrays['B'].transpose(0,2,1)
        output=hidden@arrays['C'].transpose(0,2,1)
        if step>=burn:
            mse+=np.mean((output-memory)**2,axis=-1)/horizon
            discrepancy+=np.mean((output-bcl)**2,axis=-1)/horizon
            baseline+=np.mean((bcl-memory)**2,axis=-1)/horizon
    for i,row in enumerate(allrows):
        row['heldout_mse']=float(mse[i].mean())
        row['heldout_mse_se']=float(mse[i].std(ddof=1)/np.sqrt(batch))
        row['heldout_bcl_discrepancy']=float(discrepancy[i].mean())
        row['heldout_bcl_discrepancy_se']=float(discrepancy[i].std(ddof=1)/np.sqrt(batch))
    assert max(r['heldout_bcl_discrepancy'] for r in rows)<1e-20
    checks=dict(covariance_max_absolute_error=max(errors),
        heldout_trajectories=batch,burn_in=burn,scored_steps=horizon,input_seed=20261121,
        heldout_bcl_mse=float(baseline.mean()),heldout_bcl_mse_se=float(baseline.std(ddof=1)/np.sqrt(batch)),
        theoretical_bcl_mse=BASE,exact_control_max_discrepancy=max(r['heldout_bcl_discrepancy'] for r in rows))
    data['runs']=allrows
    data['validation']=checks
    data['control_metadata']=json.loads((ROOT/'controls.json').read_text())['metadata']
    if scratch_data: data['scratch_metadata']=scratch_data['metadata']
    (ROOT/'dashboard_data.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    print(json.dumps(checks,indent=2),flush=True)


if __name__=='__main__': main()
