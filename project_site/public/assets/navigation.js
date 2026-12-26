(async()=>{
  try{
    const response=await fetch('/experiments.json');if(!response.ok)return;
    const experiments=await response.json(),nav=document.querySelector('.sidebar nav');if(!nav)return;
    nav.replaceChildren();
    const home=document.createElement('a');home.href='/';home.textContent='All experiments';if(location.pathname==='/')home.className='active';nav.append(home);
    for(const item of experiments){const a=document.createElement('a');a.href=item.href;a.textContent=item.title;if(location.pathname===item.href)a.className='active';nav.append(a);}
  }catch(error){console.warn('Experiment navigation unavailable:',error.message);}
})();
