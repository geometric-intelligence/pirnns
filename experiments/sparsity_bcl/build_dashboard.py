"""Embed measured results into the interactive experiment viewer."""
import csv
import json
import sys
from pathlib import Path

ROOT=Path(__file__).parent
target=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'dashboard.html'
data=json.loads((ROOT/'results/dashboard_data.json').read_text())
fields=['id','protocol','seed','penalty','lambda_','population_mse','excess_mse','covariance_pr','neuron_pr','activity_ratio','weight_l1','weight_hoyer','spectral_radius','state_rms','input_norm','readout_norm','heldout_mse','heldout_mse_se','heldout_bcl_discrepancy','heldout_bcl_discrepancy_se']
with (ROOT/'results/summary.csv').open('w') as file:
    writer=csv.DictWriter(file,fieldnames=fields,extrasaction='ignore')
    writer.writeheader();writer.writerows(data['runs'])
for r in data['runs']:
    # Retain endpoints, and at most about 30 measured checkpoints per history.
    trace=r['trace']; stride=max(1,len(trace)//24)
    r['trace']=trace[::stride]+([trace[-1]] if trace[-1] not in trace[::stride] else [])
    r.pop('impulse')
def compact(value):
    if isinstance(value,float):return float(f'{value:.9g}')
    if isinstance(value,list):return [compact(v) for v in value]
    if isinstance(value,dict):return {k:compact(v) for k,v in value.items()}
    return value
data=compact(data)
initial={'charts':[
    {'id':'bcl-dimensions','title':'Representation versus λ','spec':{'type':'line','x':'condition','y':'value','series':'metric','yDomain':[0,16]},'rows':[]},
    {'id':'bcl-fidelity','title':'Prediction versus λ','spec':{'type':'line','x':'condition','y':'mean'},'rows':[]}]}
html=(ROOT/'dashboard.template.html').read_text().replace('__DATA__',json.dumps(data,separators=(',',':'),allow_nan=False).replace('<','\\u003c')).replace('__INITIAL_CHART__',json.dumps(initial))
target.parent.mkdir(parents=True,exist_ok=True);target.write_text(html)
assert target.stat().st_size<1_000_000,target.stat().st_size
print(target, target.stat().st_size,'bytes')
