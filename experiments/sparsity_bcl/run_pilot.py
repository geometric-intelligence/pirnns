"""CPU population-loss experiment for the stationary signed flip-flop task.

Independent pilot, not a modification of the paper reproduction pipeline.
See README.md for equations, controls and limitations.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_discrete_lyapunov

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
P = torch.tensor([0.01, 0.005, 0.0025])
POLES = 1 - P
BASE = float(((1 - P) / (2 - P)).mean())
N = 16
ALPHA = 1 - np.exp(-0.1)
CONDITIONS = [('none', 0.)] + [('weight_l1', x) for x in [.0003, .003, .03, .3]] + [('activity_ratio', x) for x in [-.3, -.03, -.003, -.0003, .0003, .003, .03, .3]]


def covariance(A, B):
    # Smith doubling: 2**16 impulse-response terms, differentiable and batched.
    S = (B * P) @ B.mT
    power = A
    for _ in range(16):
        S = S + power @ S @ power.mT
        power = power @ power
    return (S + S.mT) / 2


def quantities(A, B, C):
    S = covariance(A, B)
    eye = torch.eye(N)
    cross = torch.linalg.solve(eye - POLES[None, :, None, None] * A[:, None],
                               (B * P).mT[..., None]).squeeze(-1).mT
    discrepancy = ((C @ S @ C.mT).diagonal(dim1=-2, dim2=-1).sum(-1)
                   - 2 * (C @ cross).diagonal(dim1=-2, dim2=-1).sum(-1)
                   + (1 / (2 - P)).sum()) / 3
    rms = S.diagonal(dim1=-2, dim2=-1).clamp_min(1e-16).sqrt()
    ratio = rms.sum(-1) / (N**.5 * rms.norm(dim=-1))
    recurrent = (A - (1 - ALPHA) * eye) / ALPHA
    l1 = recurrent.abs().mean(dim=(-1, -2))
    return discrepancy, ratio, l1, S


def metrics(A, B, C):
    A, B, C = (x.detach().numpy() for x in (A, B, C))
    S = solve_discrete_lyapunov(A, (B * P.numpy()) @ B.T)
    O = solve_discrete_lyapunov(A.T, C.T @ C)
    vals, U = np.linalg.eigh((S + S.T) / 2)
    root = (U * np.sqrt(np.maximum(vals, 0))) @ U.T
    hsv = np.sqrt(np.maximum(np.linalg.eigvalsh(root @ O @ root), 0))[::-1]
    energy = np.diag(S)
    diag = np.sqrt(np.maximum(energy, 0))
    cross = np.column_stack([np.linalg.solve(np.eye(N)-float(a)*A, B[:, j]*float(P[j])) for j, a in enumerate(POLES)])
    discrepancy = float((np.trace(C@S@C.T)-2*np.trace(C@cross)+float((1/(2-P)).sum()))/3)
    impulse, current = [], B.copy()
    for k in range(1600):
        if k in [0, 1, 10, 50, 100, 200, 400, 800, 1599]:
            impulse.append({'lag': k, 'model': (C@current).diagonal().tolist(), 'bcl': (POLES.numpy()**k).tolist()})
        current = A @ current
    W = (A - (1-ALPHA)*np.eye(N))/ALPHA
    return dict(excess_mse=discrepancy, population_mse=BASE+discrepancy,
        covariance_pr=float(np.trace(S)**2/np.trace(S@S)),
        neuron_pr=float(energy.sum()**2/(energy@energy)),
        activity_ratio=float(diag.sum()/(N**.5*np.linalg.norm(diag))),
        weight_l1=float(np.mean(np.abs(W))),
        weight_hoyer=float((N-np.abs(W).sum()/np.linalg.norm(W))/(N-1)),
        spectral_radius=float(max(abs(np.linalg.eigvals(A)))),
        state_rms=float(np.sqrt(np.trace(S))), input_norm=float(np.linalg.norm(B)),
        readout_norm=float(np.linalg.norm(C)),
        covariance_eigenvalues=np.maximum(vals,0)[::-1].tolist(), neuron_variance=energy.tolist(),
        hankel_singular_values=hsv.tolist(), impulse=impulse)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=1800)
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--initialization', choices=['bcl','random'], default='bcl')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'results')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.time()
    labels = [(seed, kind, lam) for seed in range(args.seeds) for kind, lam in CONDITIONS]
    As, Bs, Cs = [], [], []
    for seed, _, _ in labels:
        rng = np.random.default_rng(seed)
        Q = np.linalg.qr(rng.normal(size=(N, N)))[0]
        poles = np.r_[POLES.numpy(), np.linspace(.25, .85, N-3)]
        As.append(Q @ np.diag(poles) @ Q.T)
        Bs.append(Q[:, :3].copy())
        Cs.append(Q[:, :3].T.copy())
        if args.initialization == 'random':
            As[-1] = .98*np.eye(N) + .005*rng.normal(size=(N,N))/np.sqrt(N)
            Bs[-1] = rng.normal(size=(N,3))/np.sqrt(N)
            Cs[-1] = .1*rng.normal(size=(3,N))/np.sqrt(N)
    A = torch.nn.Parameter(torch.tensor(np.array(As)))
    B = torch.nn.Parameter(torch.tensor(np.array(Bs)))
    C = torch.nn.Parameter(torch.tensor(np.array(Cs)))
    lam = torch.tensor([v[2] for v in labels])
    activity = torch.tensor([v[1]=='activity_ratio' for v in labels])
    opt = torch.optim.Adam([A, B, C], lr=0.0001)
    traces = [[] for _ in labels]
    for step in range(args.steps + 1):
        excess, ratio, l1, S = quantities(A, B, C)
        if step % 50 == 0 or step == args.steps:
            with torch.no_grad():
                pr = S.diagonal(dim1=-2,dim2=-1).sum(-1)**2 / (S*S).sum((-1,-2))
                energy = S.diagonal(dim1=-2,dim2=-1)
                npr = energy.sum(-1)**2 / (energy**2).sum(-1)
                for i in range(len(labels)):
                    traces[i].append(dict(step=step, excess_mse=float(excess[i]), covariance_pr=float(pr[i]), neuron_pr=float(npr[i]), regularizer=float(ratio[i] if activity[i] else l1[i])))
            print(json.dumps(dict(step=step, seconds=round(time.time()-start,1), max_excess=float(excess.max().detach()), min_pr=float(pr.min()), max_neuron_pr=float(npr.max()))), flush=True)
        if step == args.steps:
            break
        objective = excess + lam * torch.where(activity, ratio, l1)
        opt.zero_grad()
        objective.sum().backward()
        # Clip each run separately; summing independent objectives doesn't couple runs.
        with torch.no_grad():
            norm = sum((x.grad*x.grad).sum(tuple(range(1,x.ndim))) for x in [A,B,C]).sqrt().clamp_min(1e-12)
            for x in [A,B,C]:
                x.grad.mul_((1/norm).clamp_max(1).reshape(-1,*([1]*(x.ndim-1))))
        opt.step()
        with torch.no_grad():
            # Contraction bound prevents divergent stationary covariances.
            u,s,vh = torch.linalg.svd(A, full_matrices=False)
            A.copy_((u*s.clamp_max(.9995).unsqueeze(-2))@vh)
            for x in [B,C]:
                x.mul_((8/x.flatten(1).norm(dim=1).clamp_min(1e-12)).clamp_max(1).reshape(-1,1,1))
    rows = []
    for i,(seed,kind,value) in enumerate(labels):
        row = dict(id=f'{args.initialization}_{kind}_{value:g}_s{seed}', seed=seed, penalty=kind, lambda_=value, protocol='from_scratch' if args.initialization=='random' else 'free_population', trace=traces[i])
        row.update(metrics(A[i],B[i],C[i]))
        rows.append(row)
    np.savez_compressed(args.output/'models.npz', A=A.detach().numpy(), B=B.detach().numpy(), C=C.detach().numpy())
    payload = dict(metadata=dict(width=N,seeds=args.seeds,steps=args.steps,learning_rate=.0001,
        p_pulse=P.tolist(),bcl_mse=BASE,loss='exact stationary population MSE',
        initialization='Random contracting recurrence, random input/readout' if args.initialization=='random' else 'Exact BCL, random orthogonal embedding, unforced silent modes',
        contraction_bound=.9995,bc_frobenius_bound=8.,covariance_terms=65536,
        activity_penalty='L1 / (sqrt(N) L2) of stationary neuron RMS; not per-timestep L1',
        weight_penalty='Mean absolute effective leaky recurrent weights',
        runtime_seconds=time.time()-start,torch_version=torch.__version__),runs=rows)
    (args.output/'results.json').write_text(json.dumps(payload,indent=2,allow_nan=False))
    print('SAVED',len(rows),'runs to',args.output,flush=True)


if __name__=='__main__':
    main()
