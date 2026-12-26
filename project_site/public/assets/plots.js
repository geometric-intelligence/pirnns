/* Shared offline charts. Scale changes never shift or take absolute values. */
window.ResearchCharts=(()=>{
  const palette=['#245bcc','#b65b12','#188168','#a43c69','#7952b3','#626b78','#ca9417','#19a0a8'];
  const records=new WeakMap();
  const format=v=>v===0?'0':Math.abs(v)<.001?v.toExponential(3):Number(v.toPrecision(6)).toString();
  function prepare(traces,xScale,yScale){
    let nonpositive=0,missing=0;
    const filtered=traces.map(trace=>{
      const xs=trace.x||[],ys=trace.y||[],x=[],y=[];
      for(let i=0;i<Math.max(xs.length,ys.length);i++){
        const valid=typeof xs[i]==='number'&&Number.isFinite(xs[i])&&typeof ys[i]==='number'&&Number.isFinite(ys[i]);
        const positive=valid&&!(xScale==='log'&&xs[i]<=0)&&!(yScale==='log'&&ys[i]<=0);
        if(!valid)missing++;else if(!positive)nonpositive++;
        x.push(positive?xs[i]:null);y.push(positive?ys[i]:null);
      }
      return {...trace,x,y,connectgaps:false};
    });
    return {traces:filtered,nonpositive,missing};
  }
  function setup(host){
    if(records.has(host))return records.get(host);
    host.replaceChildren();host.classList.add('interactive-chart');
    const toolbar=document.createElement('div');toolbar.className='plot-toolbar';
    const state={x:'linear',y:'linear'};
    try{Object.assign(state,JSON.parse(localStorage.getItem(`timescales-axis:${location.pathname}:${host.id}`))||{});}catch{}
    const selects={};
    for(const axis of ['x','y']){
      if(!['linear','log'].includes(state[axis]))state[axis]='linear';
      const label=document.createElement('label');label.textContent=`${axis.toUpperCase()} axis`;
      const select=document.createElement('select');select.setAttribute('aria-label',`${host.id} ${axis.toUpperCase()} axis scale`);
      for(const [value,text] of [['linear','Linear'],['log','Log']]){const option=document.createElement('option');option.value=value;option.textContent=text;select.append(option);}
      select.value=state[axis];label.append(select);toolbar.append(label);selects[axis]=select;
    }
    const reset=document.createElement('button');reset.type='button';reset.textContent='Reset view';toolbar.append(reset);
    const pan=document.createElement('button');pan.type='button';pan.textContent='Enable pan';toolbar.append(pan);
    const download=document.createElement('button');download.type='button';download.textContent='Save SVG';toolbar.append(download);
    const node=document.createElement('div');node.className='plot-canvas';node.style.height='390px';
    const notice=document.createElement('p');notice.className='plot-notice';notice.setAttribute('aria-live','polite');host.append(toolbar,node,notice);
    const record={state,node,notice,selects,host,options:null,ready:Promise.resolve()};records.set(host,record);
    for(const axis of ['x','y'])selects[axis].addEventListener('change',()=>{
      state[axis]=selects[axis].value;try{localStorage.setItem(`timescales-axis:${location.pathname}:${host.id}`,JSON.stringify(state));}catch{}draw(record);
    });
    reset.addEventListener('click',()=>Plotly.relayout(node,{'xaxis.autorange':true,'yaxis.autorange':true}));
    pan.addEventListener('click',()=>{record.dragmode=record.dragmode==='pan'?'zoom':'pan';pan.textContent=record.dragmode==='pan'?'Enable zoom':'Enable pan';Plotly.relayout(node,{dragmode:record.dragmode});});
    download.addEventListener('click',()=>Plotly.downloadImage(node,{format:'svg',filename:host.id}));
    new ResizeObserver(()=>{if(node.data)Plotly.Plots.resize(node);}).observe(host);
    return record;
  }
  function draw(record){
    const {options,state,node,notice}=record;if(!options)return;
    const prepared=prepare(options.traces,state.x,state.y);
    const shapes=(options.references||[]).filter(r=>!(state[r.axis]==='log'&&r.value<=0)).map(r=>r.axis==='x'?{type:'line',xref:'x',yref:'paper',x0:r.value,x1:r.value,y0:0,y1:1,line:{color:r.color||'#748399',width:1.2,dash:'dash'}}:{type:'line',xref:'paper',yref:'y',x0:0,x1:1,y0:r.value,y1:r.value,line:{color:r.color||'#748399',width:1.2,dash:'dash'}});
    const layout={autosize:true,height:options.height||390,margin:{l:72,r:24,t:20,b:85},paper_bgcolor:'transparent',plot_bgcolor:'#fff',font:{family:'-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif',size:14,color:'#172334'},
      xaxis:{title:{text:options.xLabel,standoff:12},type:state.x,autorange:true,gridcolor:'#e6ebf2',zerolinecolor:'#b8c3d2'},
      yaxis:{title:{text:options.yLabel,standoff:12},type:state.y,autorange:true,gridcolor:'#e6ebf2',zerolinecolor:'#b8c3d2'},
      hovermode:options.hovermode||'closest',hoverlabel:{font:{size:14}},showlegend:options.showLegend!==false,
      legend:{orientation:'h',y:-.28,x:0,font:{size:12}},shapes,dragmode:record.dragmode||'zoom',uirevision:`${options.revision||'data'}:${state.x}:${state.y}`};
    if(options.equalAspect&&state.x==='linear'&&state.y==='linear')layout.yaxis.scaleanchor='x';
    if(options.xTicks&&state.x==='linear')Object.assign(layout.xaxis,{tickmode:'array',tickvals:options.xTicks.values,ticktext:options.xTicks.labels});
    const traces=prepared.traces.map((trace,index)=>{
      const name=String(trace.name||'Observation').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll(' · ','<br>');
      const hover=name+'<br>'+(trace.hovertemplate||'X %{x:.7g}<br>Y %{y:.7g}<extra></extra>').replace(/<extra>.*?<\/extra>/,'<extra></extra>');
      return {type:'scatter',mode:'lines',line:{width:1.6,color:palette[index%palette.length]},...trace,hovertemplate:hover};
    });
    const messages=[];
    if(prepared.nonpositive)messages.push(`${prepared.nonpositive.toLocaleString()} nonpositive observations are hidden on the selected log axis/axes; no offsets or absolute values are applied.`);
    if(prepared.missing)messages.push(`${prepared.missing.toLocaleString()} missing or undefined observations remain gaps.`);
    if(!traces.some(t=>t.x.some(x=>x!==null)))messages.push('No observations are visible at these scales. Try linear axes.');
    if(options.note)messages.push(options.note);notice.textContent=messages.join(' ');notice.hidden=!messages.length;
    record.host.dataset.xScale=state.x;record.host.dataset.yScale=state.y;record.host.dataset.hiddenObservations=String(prepared.nonpositive);
    record.ready=Plotly.react(node,traces,layout,{responsive:true,displayModeBar:false,displaylogo:false,scrollZoom:true}).then(()=>{
      record.host.dataset.ready='true';node.removeAllListeners('plotly_click');
      if(options.onSelect)node.on('plotly_click',event=>{const p=event.points[0];if(p&&p.customdata)options.onSelect(p.customdata);});
    }).catch(error=>{notice.hidden=false;notice.textContent=`Plot error: ${error.message}`;record.host.dataset.error=error.message;});return record.ready;
  }
  function plot(host,options){const record=setup(host);record.options=options;return draw(record);}
  function scatter(host,{labels,points,yLabel,reference,onSelect}){
    const groups=new Map();for(const p of points){const key=`${p.series}:${p.seed}`;if(!groups.has(key))groups.set(key,[]);groups.get(key).push(p);}
    const traces=[...groups.values()].map(group=>({name:`${group[0].name} · seed ${group[0].seed}`,mode:'markers',marker:{size:7,color:palette[group[0].series%palette.length],symbol:group[0].series===1?'square':'circle'},x:group.map(p=>Number(labels[p.index])),y:group.map(p=>p.value),customdata:group,hovertemplate:'λ %{x:.7g}<br>Value %{y:.7g}<extra>%{fullData.name}</extra>'}));
    return plot(host,{traces,xLabel:'Regularization strength λ',yLabel,references:reference===undefined?[]:[{axis:'y',value:reference}],onSelect,showLegend:false,note:'Each point is a measured seed. No curve is fitted. Signed λ requires a linear X axis to show both signs.'});
  }
  function line(host,{series,xLabel,yLabel}){return plot(host,{traces:series.map(s=>({name:s.name,x:s.points.map(p=>p.x),y:s.points.map(p=>p.y),mode:'lines+markers',marker:{size:3}})),xLabel,yLabel});}
  function bars(host,{values,yLabel,xLabel}){return plot(host,{traces:[{name:yLabel,type:'bar',x:values.map((_,i)=>i+1),y:values,marker:{color:palette[0]}}],xLabel,yLabel,showLegend:false});}
  return {plot,scatter,line,bars,format,prepare,palette,whenReady:host=>records.get(host)?.ready||Promise.resolve()};
})();
