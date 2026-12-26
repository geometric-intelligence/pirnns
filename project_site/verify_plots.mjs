import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
const context=vm.createContext({window:{}});
vm.runInContext(fs.readFileSync(new URL('./public/assets/plots.js',import.meta.url),'utf8'),context);
const prepare=context.window.ResearchCharts.prepare;
const traces=[{x:[-1,0,1,10,100],y:[2,3,0,-4,5]}];
for(const [x,y,expected] of [['linear','linear',0],['log','linear',2],['linear','log',2],['log','log',4]]){
 const out=prepare(traces,x,y);assert.equal(out.nonpositive,expected);
 assert.equal(out.traces[0].x.length,5);assert.equal(out.traces[0].connectgaps,false);
}
assert.deepEqual(traces,[{x:[-1,0,1,10,100],y:[2,3,0,-4,5]}]);
const gaps=prepare([{x:[1,2,3],y:[2,null,4]}],'linear','linear');assert.equal(gaps.missing,1);assert.equal(gaps.traces[0].y[1],null);
assert.equal(prepare([{x:[1,2],y:[0,-1]}],'linear','log').traces[0].y.every(v=>v===null),true);
console.log('Independent axis masks, zero/negative handling, missing gaps, and input preservation passed.');
