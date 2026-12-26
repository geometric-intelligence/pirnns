"""Read-only remote export: run with the existing Daisy Torch environment."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import eig
from scipy.optimize import linear_sum_assignment

ROOT=Path('/home/facosta/iclr2027-rebuttal/timescales/timescales/logs/experiments/rebuttal_driven_resonator/g0.5')
payload={'source':'Archived rebuttal_driven_resonator/g0.5, Daisy','runs':[],'sha256':{}}
def load(path):
    payload['sha256'][str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return torch.load(path,map_location='cpu',weights_only=False)
for seed in range(3):
    root=ROOT/f'seed_{seed}'
    metadata=json.loads((root/'task_metadata.json').read_text())
    training=json.loads((root/'training_losses.json').read_text())
    targets=np.array([complex(p['real'],p['imag_abs']) for p in metadata['target_poles']])
    checkpoints=[(0,root/'checkpoints/untrained.ckpt')]+[(step,root/f'checkpoints/checkpoint-step={step:06d}.ckpt') for step in range(250,3001,250)]
    analyses=[]
    for step,path in checkpoints:
        state=load(path)['state_dict']
        alpha=state['model.rnn_step.alphas'].numpy().astype(float)
        A=np.diag(1-alpha)+alpha[:,None]*.5*state['model.rnn_step.W_rec.weight'].numpy()
        B=alpha[:,None]*state['model.rnn_step.W_in.weight'].numpy()
        C=state['model.W_out.weight'].numpy().astype(float)
        values,left,right=eig(A,left=True,right=True)
        overlap=np.sum(left.conj()*right,axis=0)
        residues=(C@right)*(left.conj().T@B).T/overlap[None,:]
        analyses.append(dict(step=step,A=A,B=B,C=C,values=values,right=right,residues=residues))
    last=analyses[-1];available=np.flatnonzero(last['values'].imag>1e-7)
    ri,ci=linear_sum_assignment(abs(targets[:,None]-last['values'][available][None,:]))
    selected=np.empty(3,dtype=int);selected[ri]=available[ci]
    records=[[] for _ in range(3)]
    next_vectors=last['right'][:,selected]
    for item in analyses[::-1]:
        if item is last:indices=selected
        else:
            vectors=item['right'];scores=abs(next_vectors.conj().T@vectors)/(np.linalg.norm(next_vectors,axis=0)[:,None]*np.linalg.norm(vectors,axis=0)[None,:])
            ri,ci=linear_sum_assignment(-scores);indices=np.empty(3,dtype=int);indices[ri]=ci
        next_vectors=item['right'][:,indices]
        for channel,index in enumerate(indices):
            z=item['values'][index];radius=abs(z);angle=abs(np.angle(z))
            records[channel].append(dict(step=item['step'],real=float(z.real),imag=float(z.imag),decay=float(-1/np.log(radius)) if 0<radius<1 else None,period=float(2*np.pi/angle) if angle>1e-9 else None,residue=float(abs(item['residues'][channel,index]))))
    impulse=[];state=last['B'].copy()
    for lag in range(256):impulse.append((last['C']@state)[:,0].tolist());state=last['A']@state
    payload['runs'].append(dict(seed=seed,training=training,metadata=metadata,final_spectrum=[[float(z.real),float(z.imag)] for z in last['values']],selected_poles=[[float(last['values'][i].real),float(last['values'][i].imag)] for i in selected],records=[list(reversed(r)) for r in records],impulse=impulse))
print(json.dumps(payload,separators=(',',':'),allow_nan=False))
