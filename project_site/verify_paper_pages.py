"""Check manuscript coverage and numerical fidelity of exported panel data."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent;WORK=HERE.parent;PUBLIC=HERE/'public'
coverage=json.loads((PUBLIC/'data/figure-coverage.json').read_text())
assert coverage['experimental_count']==coverage['mapped_count']==4
assert len(coverage['figures'])==5
for source,digest in coverage['source_sha256'].items():assert hashlib.sha256((WORK/source).read_bytes()).hexdigest()==digest,source
counts={}
for item in json.loads((PUBLIC/'experiments.json').read_text()):
    assert (PUBLIC/item['href'].lstrip('/')/'index.html').exists(),item['href']
    if item['href']=='/experiments/sparsity-bcl/':continue
    slug=item['href'].strip('/').split('/')[-1];data=json.loads((PUBLIC/'data'/f'{slug}.json').read_text())
    counts[slug]=len(data['panels']);ids=set()
    for panel in data['panels']:
        assert panel['id'] not in ids;ids.add(panel['id'])
        assert panel['traces'],panel['id']
        for trace in panel['traces']:
            assert len(trace['x'])==len(trace['y']),(panel['id'],trace['name'])
            assert any(x is not None and y is not None for x,y in zip(trace['x'],trace['y'])),panel['id']
    html=(PUBLIC/item['href'].lstrip('/')/'index.html').read_text()
    assert '__TITLE__' not in html and '__SLUG__' not in html
assert counts=={'linear-realizations':7,'nonlinear-memory':8,'filtered-cubic':4,'driven-resonator':8}

results=WORK/'code/timescales/experiment_results'
analysis=results/'figure3_mse_current/data/rich_mse/analysis'
with np.load(analysis/'checkpoint_500_vs_final_640traj/geometry.npz') as geometry,np.load(analysis/'fixed_points_final/fixed_points.npz') as fixed:
    expected=(fixed['hidden']-geometry['pca_mean'])@geometry['pca_components'][:3].T
data=json.loads((PUBLIC/'data/nonlinear-memory.json').read_text());panel=next(p for p in data['panels'] if p['id']=='nonlinear-geometry-final')
markers=[t for t in panel['traces'] if t['name'].startswith('Stable fixed point')]
np.testing.assert_allclose([[t['x'][0],t['y'][0]] for t in markers],expected[[0,2,4,6],:2],rtol=1e-6,atol=1e-6)

# Dense reconstructions must join exactly to the archived cubic trajectories.
reference=json.loads((results/'figure4_exploration/data/filtered_cubic_s05_8k/reference_losses.json').read_text())
for beta in [0,.25,.5,1,2]:
    for seed in range(3):
        rel=Path(f'init1_beta{beta:g}/seed_{seed}/training_losses.json')
        original=json.loads((results/'figure4_exploration/data/all_curves'/rel).read_text())
        dense=json.loads((results/'figure4_curvature_v1/data/filtered_cubic_s1_early_dense'/rel).read_text())
        boundary=dense['steps'].index(50);assert original['steps'][0]==50
        np.testing.assert_allclose(original['val_losses'][0],dense['val_losses'][boundary],rtol=1e-10,atol=1e-12)
        for order in ['order_1','order_3']:np.testing.assert_allclose(original['val_component_recoveries'][order][0],dense['val_component_recoveries'][order][boundary],rtol=1e-10,atol=1e-12)

resonator=json.loads((HERE/'source_data/resonator.json').read_text());errors=[]
for run in resonator['runs']:
    assert len(run['records'][0])==13
    for z,pole in zip(run['selected_poles'],run['metadata']['target_poles']):errors.append(abs(complex(*z)-complex(pole['real'],pole['imag_abs'])))
assert max(errors)<.006
report={'manuscript_experimental_figures':4,'mapped':4,'panels':counts,'fixed_point_basis_check':'passed','cubic_splice_checks':15,'resonator_max_pole_error':max(errors),'source_checksums':'passed'}
(HERE/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
