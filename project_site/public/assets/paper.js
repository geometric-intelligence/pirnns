(()=>{
  const $=id=>document.getElementById(id),slug=document.body.dataset.experiment;
  async function start(){
    try{
      const response=await fetch(`/data/${slug}.json`);if(!response.ok)throw new Error(`Data request returned HTTP ${response.status}`);
      const data=await response.json();
      $('figure-label').textContent=data.figure.toUpperCase();$('description').textContent=data.description;
      $('download-data').href=`/data/${slug}.json`;
      const coverage=await (await fetch('/data/figure-coverage.json')).json();
      for(const figure of coverage.figures.filter(f=>f.page===location.pathname)){
        const a=document.createElement('a');a.href='/figures/'+figure.file.split('/').at(-1);a.textContent='Open the manuscript figure (PDF)';a.target='_blank';a.rel='noopener';$('figure-links').append(a);
      }
      for(const note of data.notes){const p=document.createElement('p');p.textContent=note;$('paper-notes').append(p);}
      for(const [key,value] of Object.entries(data.settings)){
        const tr=document.createElement('tr'),th=document.createElement('th'),td=document.createElement('td');th.textContent=key;td.textContent=Array.isArray(value)?value.join(', '):String(value);tr.append(th,td);$('settings').append(tr);
      }
      const seeds=[...new Set(data.panels.filter(p=>p.filterSeed).flatMap(p=>p.traces.map(t=>t.meta?.seed)).filter(v=>v!==null&&v!==undefined))].sort((a,b)=>a-b);
      for(const seed of seeds){const option=document.createElement('option');option.value=String(seed);option.textContent=`Seed ${seed}`;$('paper-seed').append(option);}
      $('paper-seed').disabled=!seeds.length;
      const hosts=new Map();
      for(const p of data.panels){
        const section=document.createElement('article');section.className='panel';
        const title=document.createElement('h2');title.textContent=p.title;section.append(title);
        if(p.note){const note=document.createElement('p');note.className='small';note.textContent=p.note;section.append(note);}
        const host=document.createElement('div');host.id=p.id;host.className='chart';hosts.set(p.id,host);section.append(host);
        const download=document.createElement('button');download.type='button';download.textContent='Export source observations (CSV)';download.className='export-panel';
        download.addEventListener('click',()=>{
          const rows=[['series','x','y','seed']];
          for(const t of selectedTraces(p))for(let i=0;i<t.x.length;i++)rows.push([t.name,t.x[i],t.y[i],t.meta?.seed??'']);
          const csv=rows.map(r=>r.map(v=>'"'+String(v??'').replaceAll('"','""')+'"').join(',')).join('\n');
          const url=URL.createObjectURL(new Blob([csv],{type:'text/csv'})),a=document.createElement('a');a.href=url;a.download=`${p.id}.csv`;a.click();URL.revokeObjectURL(url);
        });section.append(download);$('paper-panels').append(section);
      }
      function selectedTraces(p){const seed=$('paper-seed').value;return seed==='all'||!p.filterSeed?p.traces:p.traces.filter(t=>t.meta?.seed===null||t.meta?.seed===undefined||String(t.meta.seed)===seed);}
      async function render(){
        await Promise.all(data.panels.map(p=>ResearchCharts.plot(hosts.get(p.id),{...p,note:'',traces:selectedTraces(p)})));
        $('paper-dashboard').dataset.ready='true';$('paper-dashboard').dataset.panelCount=String(data.panels.length);
      }
      $('loading').hidden=true;$('paper-dashboard').hidden=false;
      $('paper-seed').addEventListener('change',render);await render();
    }catch(error){$('loading').hidden=true;$('error').hidden=false;$('error').textContent=`Could not load this experiment: ${error.message}`;console.error(error);}
  }
  start();
})();
