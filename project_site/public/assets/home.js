async function loadExperiments(){
  const host=document.getElementById('experiments');
  try{
    const response=await fetch('/experiments.json');if(!response.ok)throw new Error(`HTTP ${response.status}`);
    const experiments=await response.json();host.replaceChildren();
    for(const experiment of experiments){
      const card=document.createElement('a');card.className='experiment-card';card.href=experiment.href;
      const date=document.createElement('p');date.className='eyebrow';date.textContent=experiment.date;
      const title=document.createElement('h2');title.textContent=experiment.title;
      const description=document.createElement('p');description.textContent=experiment.description;
      const tags=document.createElement('div');tags.className='tags';
      for(const tag of experiment.tags){const span=document.createElement('span');span.className='tag';span.textContent=tag;tags.append(span);}
      card.append(date,title,description,tags);host.append(card);
    }
    document.getElementById('experiment-count').textContent=`${experiments.length} experiment${experiments.length===1?'':'s'}`;
    const coverage=await (await fetch('/data/figure-coverage.json')).json();
    const section=document.getElementById('paper-coverage');
    section.replaceChildren();
    const count=document.createElement('p');count.textContent=`${coverage.mapped_count} of ${coverage.experimental_count} experimental figures in the active draft have interactive pages.`;section.append(count);
    for(const figure of coverage.figures){const row=document.createElement('p');const link=document.createElement('a');link.href=figure.page||'/figures/'+figure.file.split('/').at(-1);link.textContent=figure.kind==='schematic'?`${figure.file} · introductory schematic (PDF)`:`${figure.file} · interactive experiment`;row.append(link);section.append(row);}
  }catch(error){host.className='error';host.textContent=`Could not load the experiment index: ${error.message}. Start the local server using python3 project_site/serve.py.`;}
}
loadExperiments();
