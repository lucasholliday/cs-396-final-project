import {showDetails} from './sensing.js?v=studio-8';
import {drawCoach} from './film.js?v=studio-8';
import {RangeView} from './range.js?v=studio-8';
import {Dispersion} from './map.js?v=studio-8';
const $=id=>document.getElementById(id),all=q=>Array.from(document.querySelectorAll(q));
let shots=[],current=null,tab='range',range,map,focus=0,tour=false,resumeReview=false,timer=null,phase=0,goal=null,report=null,source='',seq=0,coachSeq=0,guideSeq=0,bench=[];
const names=['Address','Backswing','Top','Downswing','Impact','Finish','Practice plan'];
const fmt=(v,n=1)=>Number.isFinite(v)?v.toFixed(n):'—';
async function api(path,options){const r=await fetch(path,options);if(!r.ok){let info;try{info=(await r.json()).detail}catch{}throw new Error(typeof info==='string'?info:'Request failed ('+r.status+')')}return r.json()}
function node(tag,text,cls){const e=document.createElement(tag);e.textContent=text;if(cls)e.className=cls;return e}
function note(msg){$('alert').textContent=msg;setTimeout(()=>{if($('alert').textContent===msg)$('alert').textContent=''},4200)}
function title(r){return r.live?'Live net swing · '+r.id.slice(-4):r.session+' · Shot '+r.id.split('_').at(-1)}
function options(){const select=$('shot');select.replaceChildren();for(const r of shots)select.add(new Option(title(r)+(r.used_primary_model?'':'  ✕'),r.id))}
function header(r){
 $('shot').value=r.id;$('shotName').textContent=title(r)+'  /  7-iron';
 $('coachShot').textContent=title(r)+' · Right-handed seven-iron';
 const metrics=[
 ['Carry','best_prediction','carry','yd'],['Total','best_total_yd','total_actual','yd'],['Ball speed','best_ball_speed','ball_speed','mph'],
 ['Launch angle','best_launch_angle','launch','°'],['Launch direction','best_launch_direction','launch_direction','°'],['Curve','best_curve_ft','curve_ft','ft'],
 ['Carry side','best_carry_side_ft','carry_side_ft','ft'],['Total side','best_total_side_ft','total_side_ft','ft'],['Apex','best_height_ft','height_ft','ft'],
 ['Landing angle','best_landing_angle','landing_angle','°'],['Hang time','best_hang_time','hang_time_s','s']];
 const grid=$('kpis');grid.replaceChildren();const labels=node('div','','metricCol');
 labels.append(node('small','Shot metrics'),node('b','Model'),node('b','TrackMan'));grid.append(labels);
 for(const [name,p,t,u] of metrics){const col=node('div','','metricCol');col.append(node('small',name+' · '+u),node('b',fmt(r[p])),node('b',fmt(r[t])));grid.append(col)}
 $('sensors').textContent=Number.isFinite(r.best_prediction)?'':'⚠ Prediction withheld · '+(r.fallback_reason||r.model_source);

}
function stopTour(){tour=false;resumeReview=false;clearTimeout(timer);$('playReview').textContent='▶ Play breakdown'}
function stopGuide(){stopTour();++guideSeq;goal=null;$('pfVideo').pause();$('forward').disabled=phase===6}
function goto(tabName){
 if(!['range','details','map','coach','live','models'].includes(tabName))tabName='range';
 tab=tabName;document.body.classList.toggle('filmOpen',tab==='coach');all('.page').forEach(x=>x.classList.toggle('active',x.id===tab));all('[data-tab]').forEach(b=>b.classList.toggle('active',b.dataset.tab===tab));
 history.replaceState(null,'','#'+tab);if(tab!=='coach')stopGuide();if(tab!=='range'&&range)range.playing=false;
 if(tab==='details'&&current)showDetails(current);else $('nativeClip').pause();
 if(tab==='map')map?.draw();if(tab==='coach'&&current){setupStudio();if(!report)getCoach(false)}
}
function setupStudio(){
 const video=$('pfVideo');
 if(video.getAttribute('src')!==current.input_url)video.src=current.input_url;
 all('#steps button').forEach((b,i)=>{
   const thumb=b.querySelector('.thumb');
   if(thumb&&i<6)thumb.style.backgroundImage=current.live?'none':`url("/api/filmstrip/${encodeURIComponent(current.id)}")`;
 });
 $('filmScrub').max=current.landmarks.length-1;setPhase(phase)
}
function draw(){
 if(!current||tab!=='coach')return;
 drawCoach(current,phase,report,focus);$('filmScrub').value=Math.round($('pfVideo').currentTime*current.fps);$('filmTime').textContent=fmt($('pfVideo').currentTime,2)+' s';
}
for(const event of ['seeked','loadeddata','timeupdate'])$('pfVideo').addEventListener(event,draw);
new ResizeObserver(draw).observe($('filmStage'));$('ink').onchange=draw;$('poseLines').onchange=draw;
async function select(id){
 const token=++seq;++coachSeq;stopGuide();report=null;source='';phase=0;
 try{const r=await api('/api/shots/'+encodeURIComponent(id));if(token!==seq)return;current=r;if(tab==='details')showDetails(r);header(r);range.set(r);map.set(r);
 if(tab==='coach'){setupStudio();getCoach(false)}renderCard()}catch(e){note(e.message)}
}
 async function getCoach(online){
 const r=current,token=++coachSeq;if(!r)return;
 $('coachSource').textContent=online?'Analyzing swing video…':'Reading telemetry…';
 try{const data=await api('/api/coach/'+r.id+'?online='+online,{method:'POST'});if(current!==r||token!==coachSeq)return;
 report=data.report;source=data.source;
 draw();if(online&&data.error)note('Gemini fallback: '+data.error);renderCard()}catch(e){if(token===coachSeq)note(e.message)}
}
function renderCard(){
 $('coachSource').textContent=phase===6?'PRACTICE PLAN':'CHECKPOINT  /  '+names[phase].toUpperCase();
 $('card').replaceChildren();
 if(!report){$('card').append(node('p','Loading film notes…'));return}
 if(phase<6){
   const c=report.phases[phase],card=$('card'),stack=node('div','','coachStack');
   c.tools.forEach((item,i)=>{
     const box=node('div','','coachItem'+(i===focus?' active':''));
     box.tabIndex=0;
     box.onclick=()=>{setPhase(phase);focus=i;draw();renderCard()};
     box.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();box.click()}};
     box.append(node('h3',item.overlay),node('p',item.feedback));
     stack.append(box);
   });
   card.append(stack);
   const hasMoreNotes=focus+1<c.tools.length;
   const nextBtn=node('button',hasMoreNotes?'Next →':phase===5?'View plan →':'Play to next ▸','planLink');
   nextBtn.onclick=()=>{
     stopGuide();
     if(hasMoreNotes){focus++;draw();renderCard();}
     else{nextPhase();}
   };
   card.append(nextBtn);
 }else{
   const card=$('card');
   if(report.positive_note)card.append(node('p',report.positive_note));
   const summary=report.shot_shape_summary||report.top_focus;
   if(summary)card.append(node('p',summary));
   (report.practice||[]).forEach(d=>{
     const item=node('section','','practiceStep');
     item.append(node('h3',d.title),node('p',d.body));
     if(d.url){
       const a=node('a','Watch: '+(d.link_title||d.title)+' ↗');
       a.href=d.url;a.target='_blank';a.rel='noopener noreferrer';
       item.append(a);
     }
     card.append(item);
   });
 }
}
function showFinding(finding){
 setPhase(finding.phase);focus=finding.tool||0;draw();renderCard()
}
function setPhase(i){
 if(!current)return;phase=i;focus=0;$('mobilePhase').value=i;stopGuide();const p=current.telemetry.phases[Math.min(i,5)];$('filmPhase').textContent=names[i];$('forward').textContent=i===5?'Practice plan →':'Play to next ▸';$('pfVideo').currentTime=(p.frame+0.35)/current.fps;
 all('#steps button').forEach((b,j)=>{b.classList.toggle('chosen',i===j);b.setAttribute('aria-pressed',String(i===j))});draw();$('back').disabled=i===0;$('forward').disabled=i===6;renderCard()
}
function moveFrame(step){
 if(!current)return;
 stopGuide();
 const video=$('pfVideo'),frame=Math.round(video.currentTime*current.fps);
 video.currentTime=Math.max(0,Math.min(current.landmarks.length-1,frame+step))/current.fps;
 $('filmPhase').textContent=names[phase]+' · frame inspection';
}
$('framePrev').onclick=()=>moveFrame(-1);$('frameNext').onclick=()=>moveFrame(1);
$('crop').onclick=()=>{const b=$('crop');b.setAttribute('aria-pressed',String(b.getAttribute('aria-pressed')!=='true'));draw()};
$('expandFilm').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await $('filmPlayer').requestFullscreen()}catch{note('Full screen is unavailable in this browser.')}};
$('filmScrub').oninput=e=>{
 if(!current)return;
 const frame=Number(e.target.value),ps=current.telemetry.phases;
 let nearest=0;ps.forEach((p,i)=>{if(Math.abs(p.frame-frame)<Math.abs(ps[nearest].frame-frame))nearest=i});
 setPhase(nearest);$('pfVideo').currentTime=frame/current.fps;$('filmPhase').textContent=names[nearest]+' · frame inspection';
};
// Hold the real checkpoint frame while each matching tool and its commentary are visible.
function holdCheckpoint(){
 if(!tour)return;
 draw();renderCard();
 timer=setTimeout(()=>{
   if(!tour)return;
   if(focus+1<report.phases[phase].tools.length){focus++;holdCheckpoint();return}
   if(phase===5){stopGuide();return}
   nextPhase();
 },2800)
}
$('playReview').onclick=()=>{
 if(tour){stopGuide();resumeReview=true;$('playReview').textContent='▶ Resume breakdown';return}
 if(!current||!report)return;
 if(resumeReview){$('pfVideo').currentTime=current.telemetry.phases[phase].seconds;resumeReview=false}
 else setPhase(0);
 tour=true;$('playReview').textContent='Ⅱ Pause breakdown';holdCheckpoint();
};
function nextPhase(){if(!current||phase>=6)return;if(phase===5){setPhase(6);return}
 const token=++guideSeq,next=phase+1,v=$('pfVideo');$('filmPhase').textContent=names[phase]+' → '+names[next];goal=current.telemetry.phases[next].seconds;if(v.currentTime>=goal)v.currentTime=current.telemetry.phases[phase].seconds;v.playbackRate=Number($('rate').value);$('forward').disabled=true;
 const advance=()=>{if(token!==guideSeq||goal===null||tab!=='coach')return;draw();if(v.currentTime>=goal-.012||v.ended){const continuing=tour;setPhase(next);if(continuing){tour=true;$('playReview').textContent='Ⅱ Pause breakdown';holdCheckpoint()}return}requestAnimationFrame(advance)};
 v.play().then(()=>requestAnimationFrame(advance)).catch(()=>{stopGuide();note('Video playback unavailable. Select a checkpoint to continue.')})
}
function models(selected=0){
 $('metrics').replaceChildren();const study=$('study').value;let active;
 const ep=bench[0]?.runs?.find(x=>x.source===study)?.endpoints;
 if(ep){
  const strip=$('endpointStrip');strip.replaceChildren();
  const addCard=(cls,lbl,val,sub)=>{const d=node('div','','endCard '+cls);d.append(node('label',lbl),node('strong',val),node('small',sub));strip.append(d)};
  addCard('violet','2D Carry Landing Error',fmt(ep.landing_2d)+' yd','Median '+fmt(ep.landing_2d_med)+' yd · Carry + Side');
  addCard('sky','2D Total Rest Error',fmt(ep.rest_2d)+' yd','Median '+fmt(ep.rest_2d_med)+' yd · Total + Side');
  addCard('','Evaluated Clean Cohort',ep.n+' shots','Strict Leave-One-Golfer-Out CV');
  addCard('','Fallback Policy','0 fallbacks','Camera + Club IMU both required');
 }
 bench.forEach((target,i)=>{const m=target.runs.find(x=>x.source===study);if(!m)return;const tr=document.createElement('tr');tr.tabIndex=0;tr.onclick=()=>models(i);tr.onkeydown=e=>{if(e.key==='Enter')models(i)};
 const sc=m.sensors?.includes('IMU')?'imu':m.sensors?.includes('Coupled')?'coupled':'cam';
 const tdName=node('td',target.target);
 const tdSens=node('td',m.sensors||'Camera','sensorTag '+sc);
 const tdModel=node('td',m.model_name||m.family);
 const tdMae=node('td',fmt(m.mae)+' '+target.unit);tdMae.style.fontWeight='700';tdMae.style.color='#d5aaff';
 const tdMed=node('td',fmt(m.median)+' '+target.unit);
 const tdBase=node('td',fmt(m.baseline)+' '+target.unit);
 const tdCut=node('td','−'+fmt(100*(1-m.mae/m.baseline),0)+'%');tdCut.style.color='#51e2a4';tdCut.style.fontWeight='700';
 const tdN=node('td',String(m.n));
 tr.append(tdName,tdSens,tdModel,tdMae,tdMed,tdBase,tdCut,tdN);
 $('metrics').append(tr);if(i===selected||!active)active={m,target,tr}});
 if(!active)return;const {m,target,tr}=active;tr.className='selected';
 const grid=node('div','','modelDetailGrid');
 const b1=node('div','','modelBlock');b1.append(node('h3','How It Works'),node('p',m.how_it_works||'Uses early ball launch geometry and aligned club IMU rotation when available.'));
 const b2=node('div','','modelBlock');b2.append(node('h3','Input Features ('+m.features.length+')'));
 const ul=node('ul','','featList');for(const f of m.features)ul.append(node('li',f));b2.append(ul);
 const b3=node('div','','modelBlock');b3.append(node('h3','Held-Out LOGO Metrics'));
 const mm=node('div','','modelMetrics');
 for(const [lbl,val] of [
  ['MAE',fmt(m.mae)+' '+target.unit],
  ['Median AE',fmt(m.median)+' '+target.unit],
  ['RMSE',Number.isFinite(m.rmse)?fmt(m.rmse)+' '+target.unit:'—'],
  ['Baseline MAE',fmt(m.baseline)+' '+target.unit],
  ['Error Cut','−'+fmt(100*(1-m.mae/m.baseline),0)+'%'],
  ['Shots (N)',String(m.n)]
 ]){const cell=node('div');cell.append(node('small',lbl),node('strong',val));mm.append(cell)}
 b3.append(mm);
 grid.append(b1,b2,b3);
 $('modelDetail').replaceChildren(node('div',(m.sensors||'Camera')+'  ·  '+(m.model_name||m.family),'eyebrow'),node('h2',target.target),grid);
}
all('[data-tab]').forEach(b=>b.onclick=()=>goto(b.dataset.tab));all('[data-go]').forEach(b=>b.onclick=()=>goto(b.dataset.go));
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);function step(dir){const i=shots.findIndex(r=>r.id===$('shot').value);select(shots[(i+dir+shots.length)%shots.length].id)}
$('shot').onchange=e=>select(e.target.value);$('viewMenu').onclick=()=>{const p=$('cameraPanel');p.hidden=!p.hidden;$('viewMenu').setAttribute('aria-expanded',!p.hidden)};
$('resizePip').onclick=()=>{const pip=$('pip');pip.style.width=pip.clientWidth<225?'250px':pip.clientWidth<280?'320px':'155px'};
$('dock').onclick=()=>$('pip').classList.toggle('right');$('collapse').onclick=()=>{$('collapse').textContent=$('pip').classList.toggle('min')?'+':'−'};
$('readFilmNote').onclick=()=>$('card').scrollIntoView({block:'center'});
$('mobilePhase').onchange=e=>setPhase(Number(e.target.value));
names.forEach((name,i)=>{
 $('mobilePhase').add(new Option(name,i));
 const b=node('button','');
 if(i<6){const t=node('span','','thumb');t.style.backgroundPosition=(i*20)+'% center';b.append(t);b.append(node('span',name))}
 else{const t=node('span','','thumb planThumb');t.innerHTML='<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="8" y="2" width="8" height="4" rx="1"/><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><path d="M9 12h6M9 16h4"/></svg>';b.append(t);b.append(node('span','Plan'))}
 b.onclick=()=>setPhase(i);$('steps').append(b)
});
$('back').onclick=()=>setPhase(Math.max(0,phase-1));$('forward').onclick=()=>{stopGuide();nextPhase()};
$('study').onchange=()=>models();
const form=$('uploader'),file=form.elements.video;file.onchange=()=>$('fileName').textContent=file.files[0]?.name||'Drop your swing video here';
for(const event of ['dragenter','dragover','dragleave','drop'])$('drop').addEventListener(event,e=>{e.preventDefault();$('drop').classList.toggle('over',event==='dragover'||event==='dragenter');if(event==='drop'&&e.dataTransfer.files.length){file.files=e.dataTransfer.files;file.onchange()}});
form.onsubmit=async e=>{e.preventDefault();const data=new FormData(form);for(const k of ['club','watch'])if(!data.get(k)?.size)data.delete(k);
 const submit=form.querySelector('.primary');submit.disabled=true;$('uploadLinks').hidden=true;$('uploadStatus').textContent='Processing camera frames, pose and early ball motion…';
 try{const r=await api('/api/uploads',{method:'POST',body:data});shots.push(r);options();await select(r.id);$('uploadStatus').textContent='Swing ready · '+r.model_source;$('uploadLinks').hidden=false}catch(err){$('uploadStatus').textContent=err.message}finally{submit.disabled=false}};
async function init(){
 [shots,bench]=await Promise.all([api('/api/shots'),api('/api/benchmarks')]);options();range=new RangeView();map=new Dispersion(shots,select);models();
 goto(location.hash.slice(1));await select(shots[0].id)
}
init().catch(e=>note(e.message));
