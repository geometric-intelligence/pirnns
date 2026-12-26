/* Small local SVG renderer. No network dependencies or fitted curves. */
window.ResearchCharts=(()=>{
  const NS='http://www.w3.org/2000/svg';
  const colors=['#245bcc','#b65b12'];
  const format=value=>value===0?'0':Math.abs(value)<.001?value.toExponential(1):Number(value.toPrecision(3)).toString();
  function el(tag,attrs={},text){const node=document.createElementNS(NS,tag);for(const [key,val] of Object.entries(attrs))node.setAttribute(key,String(val));if(text!==undefined)node.textContent=text;return node;}
  function base(host,options){
    host.replaceChildren();
    const width=Math.max(270,host.getBoundingClientRect().width),height=350;
    const margin={left:64,right:18,top:22,bottom:options.categories?86:58};
    const plot={left:margin.left,right:width-margin.right,top:margin.top,bottom:height-margin.bottom};
    const svg=el('svg',{width,height,viewBox:`0 0 ${width} ${height}`,role:'img','aria-label':options.description});
    const title=el('title',{},options.description);svg.append(title);host.append(svg);
    let min=options.yMin??0,max=options.yMax??Math.max(...options.values,options.reference??0,0)*1.12;
    if(!Number.isFinite(max)||max<=min)max=min+1;
    const y=value=>plot.bottom-(value-min)/(max-min)*(plot.bottom-plot.top);
    for(let i=0;i<=4;i++){
      const value=min+(max-min)*i/4,py=y(value);
      svg.append(el('line',{x1:plot.left,x2:plot.right,y1:py,y2:py,class:'grid'}));
      svg.append(el('text',{x:plot.left-9,y:py+5,'text-anchor':'end'},format(value)));
    }
    svg.append(el('line',{x1:plot.left,x2:plot.right,y1:plot.bottom,y2:plot.bottom,class:'axis'}));
    svg.append(el('text',{x:plot.left,y:14},options.yLabel));
    const tooltip=document.createElement('div');tooltip.className='tooltip';tooltip.hidden=true;host.append(tooltip);
    function attach(mark,label,action){
      mark.setAttribute('class','mark');mark.setAttribute('tabindex','0');mark.setAttribute('role',action?'button':'img');mark.setAttribute('aria-label',label);
      mark.append(el('title',{},label));
      const show=event=>{
        tooltip.textContent=label;tooltip.hidden=false;
        const box=host.getBoundingClientRect();
        const x=event.clientX?event.clientX-box.left:Math.min(width-120,Number(mark.getAttribute('cx')??mark.getAttribute('x'))||plot.left);
        const py=event.clientY?event.clientY-box.top:30;
        tooltip.style.left=`${Math.max(0,Math.min(width-260,x+12))}px`;tooltip.style.top=`${Math.max(0,py-50)}px`;
      };
      mark.addEventListener('pointerenter',show);mark.addEventListener('focus',show);mark.addEventListener('pointerleave',()=>tooltip.hidden=true);mark.addEventListener('blur',()=>tooltip.hidden=true);
      if(action){mark.addEventListener('click',action);mark.addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();action();}});}
    }
    return {svg,plot,y,attach,width,height};
  }
  function scatter(host,{labels,points,yLabel,yMax,reference,onSelect}){
    const chart=base(host,{categories:true,description:`${yLabel}: ${points.length} individual seed observations across ${labels.length} tested regularization strengths.`,values:points.map(p=>p.value),yLabel,yMax,reference});
    const {svg,plot,y,attach}=chart;
    const step=(plot.right-plot.left)/Math.max(1,labels.length);
    const x=index=>plot.left+(index+.5)*step;
    labels.forEach((label,i)=>{const tx=x(i);svg.append(el('text',{x:tx,y:plot.bottom+22,transform:`rotate(-40 ${tx} ${plot.bottom+22})`,'text-anchor':'end'},label));});
    svg.append(el('text',{x:(plot.left+plot.right)/2,y:chart.height-7,'text-anchor':'middle'},'Tested λ · equally spaced conditions'));
    if(reference!==undefined)svg.append(el('line',{x1:plot.left,x2:plot.right,y1:y(reference),y2:y(reference),stroke:'#748399','stroke-dasharray':'5 4'}));
    for(const point of points){
      const px=x(point.index)+(point.seed-2)*Math.min(4,step*.08),py=y(point.value);
      const mark=point.series===1?el('rect',{x:px-3.5,y:py-3.5,width:7,height:7,fill:colors[1],opacity:.8}):el('circle',{cx:px,cy:py,r:4,fill:colors[0],opacity:.75});
      attach(mark,`${point.name}\nλ ${labels[point.index]} · Seed ${point.seed}\n${format(point.value)}`,()=>onSelect?.(point));svg.append(mark);
    }
    if(!points.length)svg.append(el('text',{x:(plot.left+plot.right)/2,y:130,'text-anchor':'middle'},'No runs meet the selected limit'));
  }
  function line(host,{series,xLabel,yLabel,yMax}){
    const values=series.flatMap(s=>s.points.map(p=>p.y));
    const {svg,plot,y,attach,height}=base(host,{description:`${yLabel} over ${xLabel.toLowerCase()}; ${series.map(s=>s.name).join(' and ')}.`,values,yLabel,yMax});
    const maxX=Math.max(1,...series.flatMap(s=>s.points.map(p=>p.x))),x=v=>plot.left+v/maxX*(plot.right-plot.left);
    for(let i=0;i<=4;i++){const value=maxX*i/4;svg.append(el('text',{x:x(value),y:plot.bottom+25,'text-anchor':'middle'},Math.round(value).toLocaleString()));}
    svg.append(el('text',{x:(plot.left+plot.right)/2,y:height-9,'text-anchor':'middle'},xLabel));
    series.forEach((s,i)=>{
      svg.append(el('polyline',{points:s.points.map(p=>`${x(p.x)},${y(p.y)}`).join(' '),fill:'none',stroke:colors[i%2],'stroke-width':2}));
      for(const p of s.points){const mark=el('circle',{cx:x(p.x),cy:y(p.y),r:3,fill:colors[i%2]});attach(mark,`${s.name}\nUpdate ${p.x}\n${format(p.y)}`);svg.append(mark);}
    });
  }
  function bars(host,{values,yLabel,xLabel}){
    const {svg,plot,y,attach,height}=base(host,{description:`${yLabel}, ${values.length} components.`,values,yLabel});
    const step=(plot.right-plot.left)/values.length;
    values.forEach((value,i)=>{
      const x=plot.left+step*i,top=y(value);
      const mark=el('rect',{x:x+step*.16,y:top,width:step*.68,height:Math.max(.5,plot.bottom-top),fill:colors[0]});
      attach(mark,`Component ${i+1}\n${format(value)}`);svg.append(mark);
      if(i===0||(i+1)%4===0)svg.append(el('text',{x:x+step/2,y:plot.bottom+24,'text-anchor':'middle'},i+1));
    });
    svg.append(el('text',{x:(plot.left+plot.right)/2,y:height-9,'text-anchor':'middle'},xLabel));
  }
  return {scatter,line,bars,format};
})();
