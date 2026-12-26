/* Experiment-specific state and metrics; chart primitives live in charts.js. */
(()=>{
  const $=id=>document.getElementById(id),fmt=n=>ResearchCharts.format(n);
  const defaults={protocol:'from_scratch',penalty:'activity_ratio',tolerance:.001,gate:false,lambda:0,seed:0,trajectory:'dimensions',spectrum:'hankel_singular_values'};
  let data,state={...defaults};
  const contexts={from_scratch:'Random initialization · 9,000 optimizer updates · A, B and C all trainable',free_population:'Exact BCL initialization · 2,800 optimizer updates · A, B and C all trainable',exact_bcl_coordinates:'BCL predictor fixed exactly · 1,200 coordinate-optimization updates · displacement penalty included'};
  const strengths=()=>[...new Set(data.runs.filter(r=>r.penalty===state.penalty||r.penalty==='none').map(r=>r.lambda_))].sort((a,b)=>a-b);
  const runs=()=>data.runs.filter(r=>r.protocol===state.protocol&&(r.penalty===state.penalty||r.penalty==='none'));
  function fail(error){$('loading').hidden=true;$('error').hidden=false;$('error').textContent=`The dashboard could not render: ${error.message}. Refresh this page after restarting the local server if needed.`;console.error(error);}
  function save(){try{localStorage.setItem('timescales-sparsity-state',JSON.stringify(state));}catch{}}
  function inspect(point){state.lambda=strengths()[point.index];state.seed=point.seed;render();save();}
  function render(){
    const ls=strengths();if(!ls.includes(state.lambda))state.lambda=0;
    for(const key of ['protocol','penalty','tolerance','seed','trajectory','spectrum'])$(key).value=String(state[key]);
    $('gate').checked=state.gate;$('lambda').max=ls.length-1;$('lambda').value=ls.indexOf(state.lambda);$('lambda-label').textContent=String(state.lambda);
    const all=runs(),eligible=all.filter(r=>!state.gate||r.excess_mse<=state.tolerance),labels=ls.map(String);
    $('protocol-note').textContent=contexts[state.protocol];
    const dimensions=eligible.flatMap(r=>[
      {index:ls.indexOf(r.lambda_),seed:r.seed,series:0,value:r.covariance_pr,name:'Covariance PR'},
      {index:ls.indexOf(r.lambda_),seed:r.seed,series:1,value:r.neuron_pr,name:'Neuron-energy participation'}]);
    ResearchCharts.scatter($('representation'),{labels,points:dimensions,yLabel:'Participation ratio',yMax:16,onSelect:inspect});
    ResearchCharts.scatter($('prediction'),{labels,points:eligible.map(r=>({index:ls.indexOf(r.lambda_),seed:r.seed,series:0,value:r.excess_mse,name:'Excess MSE'})),yLabel:'Excess MSE',reference:state.tolerance,onSelect:inspect});
    $('counts').textContent=ls.map(l=>`λ ${l}: ${eligible.filter(r=>r.lambda_===l).length}/5 seeds`).join(' · ');
    const selected=all.find(r=>r.seed===state.seed&&r.lambda_===state.lambda);
    if(!selected)throw new Error('No saved run matches the selection');
    $('cov-pr').textContent=fmt(selected.covariance_pr);$('neuron-pr').textContent=fmt(selected.neuron_pr);$('excess').textContent=fmt(selected.excess_mse);
    $('run-note').textContent=`Seed ${state.seed} · λ ${state.lambda} · ${selected.excess_mse<=state.tolerance?'Within':'Above'} the discrepancy limit · Population task MSE ${fmt(selected.population_mse)} · Held-out BCL discrepancy ${fmt(selected.heldout_bcl_discrepancy)}`;
    const trace=[...new Map(selected.trace.map(t=>[t.step,t])).values()];
    const series=state.trajectory==='dimensions'?[
      {name:'Covariance PR',points:trace.map(t=>({x:t.step,y:t.covariance_pr}))},
      {name:'Neuron participation',points:trace.map(t=>({x:t.step,y:t.neuron_pr}))}
    ]:[{name:'Excess MSE',points:trace.map(t=>({x:t.step,y:t.excess_mse}))}];
    ResearchCharts.line($('learning'),{series,xLabel:'Optimizer updates',yLabel:state.trajectory==='dimensions'?'Participation ratio':'Excess MSE',...(state.trajectory==='dimensions'?{yMax:16}:{})});
    ResearchCharts.bars($('spectral'),{values:selected[state.spectrum],yLabel:state.spectrum==='hankel_singular_values'?'Hankel singular value':'Variance',xLabel:state.spectrum==='neuron_variance'?'Neuron index':'Ordered component'});
    const v=data.validation;
    $('validation').textContent=`${v.heldout_trajectories} shared held-out trajectories; ${v.burn_in} burn-in and ${v.scored_steps} scored steps per trajectory. Theoretical BCL MSE ${fmt(v.theoretical_bcl_mse)}; sampled BCL MSE ${fmt(v.heldout_bcl_mse)} (trajectory-level SE ${fmt(v.heldout_bcl_mse_se)}). Largest fixed-control prediction discrepancy ${fmt(v.exact_control_max_discrepancy)}.`;
    $('dashboard').dataset.ready='true';$('dashboard').dataset.selectedRun=selected.id;
  }
  async function load(){
    try{
      const response=await fetch('/data/sparsity-bcl.json');if(!response.ok)throw new Error(`Results request returned HTTP ${response.status}`);
      data=await response.json();if(data.runs.length!==195)throw new Error('Unexpected experiment run count');
      try{
        const saved=JSON.parse(localStorage.getItem('timescales-sparsity-state'));
        if(saved&&Object.hasOwn(contexts,saved.protocol)&&['activity_ratio','weight_l1'].includes(saved.penalty)&&Number.isInteger(saved.seed)&&saved.seed>=0&&saved.seed<=4&&[.00001,.0001,.001,.01].includes(saved.tolerance)&&['dimensions','prediction'].includes(saved.trajectory)&&['hankel_singular_values','covariance_eigenvalues','neuron_variance'].includes(saved.spectrum))state={...defaults,...saved};
      }catch{}
      $('loading').hidden=true;$('dashboard').hidden=false;render();
      for(const key of ['protocol','penalty','tolerance','gate','seed','trajectory','spectrum'])$(key).addEventListener('change',()=>{
        try{state[key]=key==='gate'?$(key).checked:['seed','tolerance'].includes(key)?Number($(key).value):$(key).value;render();save();}catch(error){fail(error);}
      });
      $('lambda').addEventListener('input',()=>{try{state.lambda=strengths()[Number($('lambda').value)];render();save();}catch(error){fail(error);}});
      let resizeTimer;window.addEventListener('resize',()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>{try{render();}catch(error){fail(error);}},100);});
    }catch(error){fail(error);}
  }
  load();
})();
