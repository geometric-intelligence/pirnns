import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const base=path.dirname(fileURLToPath(import.meta.url));
const html=fs.readFileSync(process.argv[2],'utf8');
const data=JSON.parse(html.match(/<script id="bcl-data" type="application\/json">([\s\S]*?)<\/script>/)[1]);
const nodes=new Map();
function element(id) {
  if(!nodes.has(id)) nodes.set(id,{value:'',checked:false,textContent:'',listeners:{},
    addEventListener(event,fn){this.listeners[event]=fn;},
    querySelector(){return this;}});
  return nodes.get(id);
}
const root={querySelector(selector){
  if(selector==='#bcl-data') return {textContent:JSON.stringify(data)};
  assert(html.includes(`id="${selector.slice(1)}"`),`Missing element ${selector}`);
  return element(selector.slice(1));
}};
const charts=[];
const window={addEventListener(){},openai:{setWidgetState(){return Promise.resolve();}}};
const context=vm.createContext({console,document:{getElementById(){return root;}},window,
  mountChart(container,config){const chart={config};charts.push(chart);return chart;}});
const script=html.match(/<script type="module">([\s\S]*?)<\/script>/)[1].replace(/^import .*;$/m,'');
vm.runInContext(script,context);
assert.equal(charts.length,3);
function change(id,value,event='change') {
  const node=element('bcl-'+id);
  if(id==='gate') node.checked=value; else node.value=String(value);
  assert(node.listeners[event],`Missing ${id} handler`);node.listeners[event]();
}
change('lambda',8,'input');
assert.equal(vm.runInContext('state.lambda',context),.3);
change('seed',4);change('trajectory','prediction');change('spectrum','neuron_variance');
change('protocol','exact_bcl_coordinates');change('gate',true);change('tolerance',.00001);
change('penalty','weight_l1');change('lambda',0,'input');
assert.equal(vm.runInContext('state.lambda',context),0);
assert(charts[1].config.rows.length>1);
assert.equal(charts[2].config.rows.length,16);
assert(element('bcl-context').textContent.includes('held fixed'));
const configurations=[];
for(const protocol of ['from_scratch','free_population','exact_bcl_coordinates'])
for(const penalty of ['activity_ratio','weight_l1'])
for(const gate of [false,true]) {
  context.testState={protocol,penalty,gate,tolerance:.001,lambda:0,seed:0,trajectory:'dimensions',spectrum:'hankel_singular_values'};
  configurations.push(vm.runInContext('buildOverview(testState)',context));
  for(const lambda of vm.runInContext('[lambdas(testState.penalty)[0],0,lambdas(testState.penalty).at(-1)]',context))
  for(const seed of [0,4]) {
    Object.assign(context.testState,{lambda,seed});
    assert(vm.runInContext('selectedRun(testState)',context));
    for(const trajectory of ['dimensions','prediction']) {
      context.testState.trajectory=trajectory;
      configurations.push(vm.runInContext('buildLearning(testState)',context));
    }
    for(const spectrum of ['hankel_singular_values','covariance_eigenvalues','neuron_variance']) {
      context.testState.spectrum=spectrum;
      configurations.push(vm.runInContext('buildSpectrum(testState)',context));
    }
  }
}
for(let i=0;i<configurations.length;i++)fs.writeFileSync(`/private/tmp/bcl-chart-state-${i}.json`,JSON.stringify(configurations[i]));
const report={runs:data.runs.length,configurations:configurations.length,checks:'module syntax, DOM lookups, initial mount, control handlers, selection endpoints, chart data updates passed',rendering:'not checked'};
fs.writeFileSync(path.join(base,'results/dashboard_validation.json'),JSON.stringify(report,null,2));
console.log(JSON.stringify(report,null,2));
