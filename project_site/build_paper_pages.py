"""Export all active manuscript experimental figures into local interactive pages."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
RESULTS=WORK/'code/timescales/experiment_results'
PAPER=WORK/'main-latex/ICLR_2027'
PUBLIC=HERE/'public'
SOURCES={}
COLORS=['#d48d13','#d45b24','#a92d35','#245bcc','#188168','#7952b3','#626b78','#19a0a8']
def record(path):
    path=Path(path);SOURCES[str(path.relative_to(WORK))]=hashlib.sha256(path.read_bytes()).hexdigest();return path
def read(path):return json.loads(record(path).read_text())
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,record(path));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
def clean(value):
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float):return value if math.isfinite(value) else None
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    return value
def trace(name,x,y,*,color=None,seed=None,mode='lines',dash=None,symbol=None,**other):
    line={'width':1.6}
    if color:line['color']=color
    if dash:line['dash']=dash
    marker={'size':5}
    if color:marker['color']=color
    if symbol:marker['symbol']=symbol
    return {**dict(name=name,x=x,y=y,mode=mode,line=line,marker=marker,meta={'seed':seed}),**other}
def panel(id,title,x,y,traces,note='',references=None,**other):return dict(id=id,title=title,xLabel=x,yLabel=y,traces=traces,note=note,references=references or [],**other)
def flat(value):return np.asarray(value,dtype=float)
def constant(name,steps,value,color=None):return trace(name,[steps[0],steps[-1]],[value,value],color=color,dash='dot')
def page(slug,title,figure,description,notes,panels,settings):
    payload=clean(dict(slug=slug,title=title,figure=figure,description=description,notes=notes,settings=settings,panels=panels))
    (PUBLIC/'data'/f'{slug}.json').write_text(json.dumps(payload,separators=(',',':'),allow_nan=False))
    target=PUBLIC/'experiments'/slug;target.mkdir(parents=True,exist_ok=True)
    template=(HERE/'paper-page.template.html').read_text()
    (target/'index.html').write_text(template.replace('__SLUG__',slug).replace('__TITLE__',title))
    return {'title':title,'href':f'/experiments/{slug}/','description':description,'date':'Draft experiment','tags':[figure,'Interactive','Archived results']}

def linear():
    root=RESULTS/'figure2_current';gain=RESULTS/'figure2_bobby_n512_completed'
    training=read(root/'data/mse_linear_training_losses.json');modes=read(root/'data/mse_linear_mode_trajectories.json')
    steps=training['steps'];panels=[]
    panels.append(panel('linear-loss','A · Task-component learning','Optimizer step','Validation MSE',[
        trace(f'τ {tau} · seed 0',steps,training['val_losses_per_bit'][f'channel_{i}'],color=COLORS[i]) for i,tau in enumerate([100,200,400])],note='Representative matched MSE-trained linear network, seed 0.'))
    ts=[]
    for i,mode in enumerate(modes['tracked_modes']):
        r=mode['records'];ts.extend([trace(f'τ {mode["task_timescale_steps"]:g} mode',[v['step'] for v in r],[v['decay_timescale_steps'] for v in r],color=COLORS[i]),constant(f'BCL τ {mode["task_timescale_steps"]:g}',[0,4000],mode['task_timescale_steps'],COLORS[i])])
    panels.append(panel('linear-timescales','B · Predictive-mode timescales','Optimizer step','Decay timescale (steps)',ts))
    tracked=read(gain/'spectral_clearance_tracked.json');spectra=read(gain/'highg_endpoint_spectra_all_seeds.json')
    spec=spectra['0.99_0'];ts=[]
    for stage in ['initial','final']:
        z=flat(spec[stage]);ts.append(trace(f'{stage} bulk · g 0.99 seed 0',z[:,0],z[:,1],mode='markers',color='#a7adb8',marker={'size':4,'opacity':.4,'color':'#a7adb8'}))
    selected=sorted([v for v in tracked['rows'] if v['gain']==.99 and v['seed']==0],key=lambda v:v['step'])
    for i,tau in enumerate([100,200,400]):
        z=flat([v['matched'][i] for v in selected]);ts.append(trace(f'τ {tau} tracked mode',z[:,0],z[:,1],color=COLORS[i],customdata=[v['step'] for v in selected],hovertemplate='Re %{x:.7g}<br>Im %{y:.7g}<br>Step %{customdata}<extra>%{fullData.name}</extra>'))
    target=flat(tracked['targets']);ts.append(trace('BCL poles',target[:,0],target[:,1],mode='markers',color='#172334',symbol='x'))
    panels.append(panel('linear-mode-plane','C · Mode trajectories and spectral bulk','Real eigenvalue','Imaginary eigenvalue',ts,equalAspect=True,note='High-gain g=0.99, seed 0, as used by the current figure builder. Log axes omit zero/negative coordinates explicitly.'))
    ts=[]
    for gi,g in enumerate([.3,.5,.7,.9,.99]):
        for seed in range(3):
            r=read(gain/f'runs/s1_g{g}/seed_{seed}/training_losses.json')
            ts.append(trace(f'g {g} · seed {seed}',r['steps'],r['val_losses'],color=COLORS[gi],seed=seed,dash=['solid','dash','dot'][seed]))
    panels.append(panel('linear-gain','D · Gain and learning speed','Optimizer step','Validation MSE',ts,note='All 15 runs, five gains × three seeds. Legend controls isolate conditions.',filterSeed=True))
    base=module('site_linear_base',root/'source/plot_figure2_six_panel_draft.py')
    for p in [gain/'spectral_clearance_tracked.json',gain/'highg_endpoint_spectra_all_seeds.json']:record(p)
    bulk,task,targets=base.endpoint_displacements(gain)
    # Plot each observation; do not replace the paper's signed displacements by magnitudes.
    groups=[('Remaining bulk',[v for v in bulk if not v['near']]),('Nearest 5%',[v for v in bulk if v['near']]),('Task modes',task)]
    ts=[]
    for index,(name,rows) in enumerate(groups):
        ts.append(trace(name,[index+1+(((k*37)%101)/100-.5)*.25 for k in range(len(rows))],[v['radial'] for v in rows],mode='markers',color=COLORS[index],customdata=[v['seed'] for v in rows],hovertemplate='Δ distance %{y:.7g}<br>Seed %{customdata}<extra>%{fullData.name}</extra>'))
    panels.append(panel('linear-displacement','E · Pole-relative spectral displacement','Mode group (display jitter)','Change in nearest-pole distance',ts,xTicks={'values':[1,2,3],'labels':[g[0] for g in groups]},references=[{'axis':'y','value':0}],note='Positive: away from a BCL pole. Negative: toward a pole. Group positions are display categories; keep X linear for their labels.'))
    near=[]
    for seed in range(3):
        rows=[v for v in bulk if v['seed']==seed];near+=sorted(rows,key=lambda v:min(abs(v['z0']-z) for z in targets))[:max(1,round(.01*len(rows)))]
    for stage,key in [('before','z0'),('after','z1')]:
        ts=[]
        for seed in range(3):
            rows=[v for v in near if v['seed']==seed];ts.append(trace(f'Nearest 1% bulk · seed {seed}',[v[key].real for v in rows],[v[key].imag for v in rows],mode='markers',color='#828b98',seed=seed))
        for i,tau in enumerate([100,200,400]):
            rows=[v for v in task if v['tau']==tau];ts.append(trace(f'Task mode τ {tau}',[v[key].real for v in rows],[v[key].imag for v in rows],mode='markers',color=COLORS[i]))
        ts.append(trace('BCL poles',targets.real,targets.imag,mode='markers',symbol='x',color='#172334'))
        panels.append(panel(f'linear-near-{stage}',f'F · Near-pole spectrum, {stage} training','Real eigenvalue','Imaginary eigenvalue',ts,equalAspect=True))
    return page('linear-realizations','Linear learning & recurrent gain','Figure 2','Task-coupled modes, gain-dependent learning, and spectral reorganization.',[
        'Panels A–B use one representative MSE-trained network; D shows three seeds per gain.',
        'C and E–F follow the current six-panel figure source. The fixed-product controls are not pooled into the paper gain sweep.',
        'Mode/bulk matching and signed displacements are recomputed with the original figure helper; all source hashes are recorded.'
    ],panels,{'Activation':'Identity','Hidden units':512,'Task':'Signed three-channel NBFF','Pulse probabilities':[.01,.005,.0025],'Gain sweep':[.3,.5,.7,.9,.99],'Seeds per gain':3,'Representative seed':0})

def nonlinear():
    root=RESULTS/'figure3_mse_current';rich=root/'data/rich_mse';analysis=rich/'analysis'
    r=read(rich/'training_losses.json');l=read(root/'data/matched_linear/training_losses.json');ref=read(root/'data/wiener_baseline.json');branches=read(analysis/'bcl_anchored_mode_trajectories/branches.json');panels=[]
    for i,tau in enumerate([100,200,400]):
        anchor=branches['branches'][i]['anchor']
        ts=[trace('Tanh · seed 0',r['steps'],r['val_losses_per_bit'][f'channel_{i}'],color=COLORS[i]),trace('Linear · seed 0',l['steps'],l['val_losses_per_bit'][f'channel_{i}'],color='#626b78',dash='dash'),constant('Finite-validation BCL',[0,4000],ref['finite_horizon_mse_per_channel'][i],'#172334'),trace('First BCL-loss crossing',[anchor['step']],[anchor['validation_mse']],color=COLORS[i],mode='markers',marker={'size':11,'color':COLORS[i],'symbol':'circle-open'})]
        panels.append(panel(f'nonlinear-loss-{tau}',f'A · Channel τ {tau}: linear versus tanh','Optimizer step','Validation MSE',ts,references=[{'axis':'x','value':b['first_unit_circle_crossing_step'],'color':COLORS[j]} for j,b in enumerate(branches['branches'])]+[{'axis':'x','value':500}],note='One matched seed. Vertical lines: step-500 geometry snapshot and the three tracked unit-circle crossings.'))
    ts=[]
    for i,b in enumerate(branches['branches']):
        for phase in dict.fromkeys(v['phase'] for v in b['records']):
            records=[v for v in b['records'] if v['phase']==phase]
            ts.append(trace(f'τ {b["task_timescale_steps"]:g} · {phase}',[v['step'] for v in records],[v['characteristic_timescale_steps'] for v in records],color=COLORS[i],dash='dash' if 'post' in phase else 'dot' if 'pre' in phase else 'solid'))
        ts.append(constant(f'BCL τ {b["task_timescale_steps"]:g}',[10,4000],b['task_timescale_steps'],COLORS[i]))
    panels.append(panel('nonlinear-modes','B · Predictive origin-Jacobian modes','Optimizer step','Characteristic timescale (steps)',ts,note=branches['definition']))
    z=np.load(record(analysis/'checkpoint_500_vs_final_640traj/geometry.npz'));bcl=np.load(record(analysis/'bcl_minimal_geometry_640traj/geometry.npz'));fixed=np.load(record(analysis/'fixed_points_final/fixed_points.npz'));vectors=np.load(record(analysis/'mode_relevance_eigenvectors_step500_640traj/eigenvectors.npz'))
    codes=z['sample_state_codes'].astype(int);assert np.array_equal(codes,bcl['cloud_state_codes'])
    keep=np.flatnonzero((codes&1)==0);chosen=keep[np.linspace(0,len(keep)-1,min(4000,len(keep)),dtype=int)]
    basis=z['pca_components'][:3];mean=z['pca_mean'];origin=(-mean)@basis.T
    early_centers=(z['hidden_centroids_step_500']-mean)@basis.T
    fixed_centers=(fixed['hidden']-mean)@basis.T
    bcl_points=np.stack([-bcl['cloud_states'][:,2],bcl['cloud_states'][:,1]],axis=1)
    bcl_centers=np.stack([-bcl['centroids'][:,2],bcl['centroids'][:,1]],axis=1)
    for name,cloud,centers,center_name,orig in [('bcl',bcl_points,bcl_centers,'State centroid',np.zeros(2)),('step500',z['cloud_pca_step_500'][:,:2],early_centers[:,:2],'State centroid',origin[:2]),('final',z['cloud_pca_final'][:,:2],fixed_centers[:,:2],'Stable fixed point',origin[:2])]:
        ts=[]
        for j,code in enumerate([0,2,4,6]):
            ix=chosen[codes[chosen]==code];label=''.join('+' if code&(1<<bit) else '−' for bit in range(3))
            ts.append(trace(f'Memory {label}',cloud[ix,0],cloud[ix,1],mode='markers',color=COLORS[j],marker={'size':3,'opacity':.22,'color':COLORS[j]}))
            ts.append(trace(f'{center_name} {label}',[centers[code,0]],[centers[code,1]],mode='markers',color=COLORS[j],symbol='x' if name=='final' else 'circle',marker={'size':12,'color':COLORS[j],'symbol':'x' if name=='final' else 'circle'}))
        ts.append(trace('Unstable origin' if name=='final' else 'Stable origin',[orig[0]],[orig[1]],mode='markers',color='#172334',symbol='diamond'))
        if name!='final':
            directions=np.array([[0,0],[0,1],[-1,0]]) if name=='bcl' else vectors['pca_direction'][:,:2]
            for j in [1,2]:ts.append(trace(f'Projected v{[100,200,400][j]}',[orig[0],orig[0]+directions[j,0]],[orig[1],orig[1]+directions[j,1]],color=COLORS[j],mode='lines+markers'))
        panels.append(panel(f'nonlinear-geometry-{name}',f'C · {dict(bcl="Minimal BCL",step500="Post-BCL network at step 500",final="Final nonlinear memory")[name]}','−z400' if name=='bcl' else 'PC1','z200' if name=='bcl' else 'PC2',ts,equalAspect=True,note=f'Display subsample: {len(chosen):,} points from the matched 80,000-state archive; y100=−1. Networks share the paper PCA basis. Projection limits are not fixed to the cropped paper view.'))
    stability=read(analysis/'origin_stability_over_training.json')['rows']
    panels.append(panel('nonlinear-stability','Diagnostic · Origin stability','Optimizer step','Origin spectral radius',[trace('Spectral radius',[v['step'] for v in stability],[v['spectral_radius'] for v in stability])],references=[{'axis':'y','value':1}],note='Stability transitions do not establish a particular bifurcation type.'))
    return page('nonlinear-memory','Linear scaffold to nonlinear memory','Figure 3','Matched learning curves, stability transitions, and the emergence of memory-state geometry.',[
        'Every experimental panel uses one representative three-channel seed; this page does not imply cross-seed robustness.',
        'Only BCL, step 500, and final geometry snapshots are available here; the page does not interpolate intermediate geometry.',
        'Panel C uses the manuscript’s two-dimensional projection and fast-bit conditioning. Dense clouds are explicitly subsampled for browser responsiveness.'
    ],panels,{'Activation':'Identity versus tanh','Hidden units':512,'Task':'Signed NBFF','Seed':0,'Geometry sequences':640,'Archived cloud states':80000,'PCA PC1–PC2 variance':float(z['pca_explained_variance_ratio'][:2].sum()),'BCL validation MSE':ref['finite_horizon_mean_mse']})

def cubic():
    source=RESULTS/'figure4_curvature_v1/source/build_figure4_curvature_v1.py';base=module('site_cubic',source)
    family=base.load_beta_family();references=base.refs();steps,components,loss=base.load_run(base.LONG)
    # Hash every input consumed by the original demixing and splice helpers.
    record(base.REFS_PATH);record(base.LONG/'training_losses.json')
    for beta in base.BETAS:
        for seed in range(3):
            for root in [base.ALL_CURVES,base.EARLY_DENSE]:record(root/f'init1_beta{beta:g}/seed_{seed}/training_losses.json')
    panels=[panel('cubic-exemplar-components','A · Resolved plateau: functional acquisition','Optimizer step','Jointly demixed recovery coefficient',[trace('First order He1',steps,components[0],color=COLORS[0]),trace('Third order He3',steps,components[1],color=COLORS[1])],note='Selected s=0.5, β=0.5, seed 2. Signed recovery estimates are retained, including negative values.'),panel('cubic-exemplar-loss','A · Resolved plateau: loss','Optimizer step','Validation MSE',[trace('Network MSE',steps,loss),constant('Finite-validation BCL',steps,references['through_he1'],'#172334'),constant('Zero predictor',steps,references['zero'],'#626b78')])]
    for key,title,ylab in [('he3','B · Curvature and cubic acquisition','He3 recovery coefficient'),('loss','B · Curvature and nonlinear escape','Validation MSE')]:
        ts=[]
        for bi,beta in enumerate(base.BETAS):
            for seed in range(3):ts.append(trace(f'β {beta:g} · seed {seed}',family[beta]['steps'],family[beta][key][seed],color=COLORS[bi],seed=seed,dash=['solid','dash','dot'][seed]))
        if key=='loss':ts.append(constant('Finite-validation BCL',[0,5000],references['through_he1'],'#172334'))
        panels.append(panel(f'cubic-curvature-{key}',title,'Optimizer step',ylab,ts,filterSeed=True,note='All three seeds at every β. Dense reconstructed samples before step 50, original archived samples from step 50 onward. The manuscript shows medians and full seed ranges; individual trajectories are exposed here.'))
    return page('filtered-cubic','Filtered cubic & nonlinear acquisition','Appendix · filtered cubic','Activation curvature, first-/third-order recovery, and the duration of the linear plateau.',[
        'Covers both panels of nonlinear_phase_diagram.pdf. Population BCL loss is 0.4; the fixed-validation reference is about 0.391.',
        'Uses the original joint Gram-matrix demixing and early/original splice. Recovery coefficients are not silently clipped to [0,1].',
        'β=0 is the exact linear limit; nonlinear acquisition is censored by the training horizon.'
    ],panels,{'Activation':'tanh(βu)/β, identity at β=0','Hidden units':128,'β values':base.BETAS,'Sweep initialization scale':1,'Seeds per β':3,'Representative run':'s=0.5, β=0.5, seed 2','Population BCL MSE':.4})

def resonator():
    data=read(HERE/'source_data/resonator.json');panels=[];ts=[]
    for run in data['runs']:
        training=run['training']
        for channel in range(3):ts.append(trace(f'Channel {channel+1} · seed {run["seed"]}',training['steps'],training['val_losses_per_bit'][f'channel_{channel}'],color=COLORS[channel],seed=run['seed'],dash=['solid','dash','dot'][run['seed']]))
    panels.append(panel('resonator-loss','A · Oscillatory-task learning','Optimizer step','Validation MSE',ts,filterSeed=True,note='All three seeds are displayed individually rather than hidden behind median/range summaries.'))
    representative=data['runs'][2];meta=representative['metadata']
    for metric,title,ylabel in [('decay','Decay times','Decay timescale (steps)'),('period','Oscillation periods','Period (steps)'),('residue','Residue magnitudes','Matched-channel residue magnitude')]:
        ts=[]
        for channel,rows in enumerate(representative['records']):
            ts.append(trace(f'Channel {channel+1} · seed 2',[v['step'] for v in rows],[v[metric] for v in rows],color=COLORS[channel]))
            if metric!='residue':
                reference=-1/np.log(meta['radii'][channel]) if metric=='decay' else 2*np.pi/meta['frequencies'][channel]
                ts.append(constant(f'BCL channel {channel+1}',[0,3000],reference,COLORS[channel]))
        panels.append(panel(f'resonator-{metric}',f'B · {title}','Optimizer step',ylabel,ts,note='Recomputed from archived 250-step checkpoints. Final poles are assigned to analytic targets and backtracked by adjacent right-eigenvector overlap; these samples are not an invented dense trajectory.'))
    ts=[]
    for run in data['runs']:
        z=flat(run['final_spectrum']);s=flat(run['selected_poles'])
        ts.append(trace(f'Final bulk · seed {run["seed"]}',z[:,0],z[:,1],mode='markers',color='#a7adb8',seed=run['seed']))
        both=np.concatenate([s,s*np.array([1,-1])]);ts.append(trace(f'Selected pairs · seed {run["seed"]}',both[:,0],both[:,1],mode='markers',color=COLORS[run['seed']],seed=run['seed'],marker={'size':9,'color':COLORS[run['seed']],'symbol':'circle-open'}))
    poles=flat([[v['real'],sign*v['imag_abs']] for v in meta['target_poles'] for sign in [1,-1]])
    ts.append(trace('Analytic BCL poles',poles[:,0],poles[:,1],mode='markers',color='#172334',symbol='x'))
    panels.append(panel('resonator-spectrum','C · Predictive conjugate pairs','Real eigenvalue','Imaginary eigenvalue',ts,equalAspect=True,filterSeed=True))
    for channel in range(3):
        ts=[trace(f'Learned · seed {run["seed"]}',list(range(len(run['impulse']))),[v[channel] for v in run['impulse']],color=COLORS[run['seed']],seed=run['seed']) for run in data['runs']]
        target=[v[channel] for v in meta['markov_parameters']][:256];ts.append(trace('Analytic BCL',list(range(len(target))),target,color='#172334',dash='dash'))
        panels.append(panel(f'resonator-impulse-{channel}',f'D · Channel {channel+1} impulse response','Lag (sequence steps)','Impulse-response amplitude',ts,filterSeed=True,note='Signed oscillatory amplitudes require linear Y to show both phases. Log Y deliberately hides nonpositive samples and breaks the curve.'))
    return page('driven-resonator','Oscillatory BCL realizations','Appendix · driven resonator','Three complex-pole pairs, learned decay and oscillation, and analytic impulse-response comparisons.',[
        'Covers panels A–D of figure2_resonator.pdf, including all three archived seeds.',
        'Exported read-only from Daisy checkpoints and task metadata. Final spectral and impulse panels are numerical reconstructions; no training was rerun.',
        'Panel B uses the available 250-step checkpoints and an explicitly documented backward mode-tracking analysis. Numerical source hashes are retained.'
    ],panels,{'Activation':'Identity','Hidden units':128,'Input dimension':1,'Output dimension':3,'Seeds':3,'Recurrent gain':.5,'Radii':meta['radii'],'Angular frequencies':meta['frequencies'],'Training updates':3000})

def main():
    (PUBLIC/'data').mkdir(exist_ok=True);(PUBLIC/'figures').mkdir(exist_ok=True)
    pages=[linear(),nonlinear(),cubic(),resonator()]
    existing=json.loads((PUBLIC/'experiments.json').read_text());pilot=[v for v in existing if v['href']=='/experiments/sparsity-bcl/']
    (PUBLIC/'experiments.json').write_text(json.dumps(pages+pilot,indent=2))
    mapping={'figure2.pdf':'linear-realizations','figure3.pdf':'nonlinear-memory','nonlinear_phase_diagram.pdf':'filtered-cubic','figure2_resonator.pdf':'driven-resonator'}
    schematics={'figure1.pdf','figure1_nm.pdf'}
    active=[];seen=set()
    def visit(path):
        path=path.resolve()
        if path in seen:return
        seen.add(path);text=record(path).read_text();text='\n'.join(re.split(r'(?<!\\)%',line)[0] for line in text.splitlines())
        for name in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',text):
            filename=Path(name).name
            if filename not in schematics and filename not in mapping:raise ValueError(f'Unmapped active figure: {name}')
            active.append(dict(source=str(path.relative_to(WORK)),file=name,kind='schematic' if filename in schematics else 'experimental',page=f'/experiments/{mapping[filename]}/' if filename in mapping else None))
            shutil.copy2(PAPER/name,PUBLIC/'figures'/filename)
        for name in re.findall(r'\\input\{([^}]+)\}',text):
            child=PAPER/(name+'.tex')
            if child.exists():visit(child)
    visit(PAPER/'main.tex')
    assert {Path(v['file']).name for v in active if v['kind']=='experimental'}==set(mapping)
    coverage={'figures':active,'experimental_count':4,'mapped_count':4,'source_sha256':SOURCES}
    (PUBLIC/'data/figure-coverage.json').write_text(json.dumps(coverage,indent=2))
    print(f'Built {len(pages)} manuscript pages; covered all 4 active experimental figures and indexed the schematic.')

if __name__=='__main__':main()
