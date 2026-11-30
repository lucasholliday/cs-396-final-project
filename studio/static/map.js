const $=id=>document.getElementById(id);
const fmt=v=>Number.isFinite(v)?v.toFixed(1):'—';
export class Dispersion{
 constructor(shots,select){
  this.shots=shots.filter(r=>r.has_trackman);this.canvas=$('mapCanvas');this.total=false;this.useCv=false;
  for(const g of ['All',...new Set(this.shots.map(s=>s.golfer))])$('golfer').add(new Option(g,g));
  for(const id of ['golfer','framesFilter','cohortFilter','distanceFilter','missFilter']){
   const el=$(id);if(el)el.onchange=()=>{this.hover=null;this.draw()};
  }
  for(const [id,total] of [['carryMode',false],['totalMode',true]])$(id).onclick=()=>{this.total=total;this.hover=null;this.draw();$('carryMode').classList.toggle('chosen',!total);$('totalMode').classList.toggle('chosen',total)};
  for(const [id,useCv] of [['logoMode',false],['cvMode',true]]){const b=$(id);if(b)b.onclick=()=>{this.useCv=useCv;this.hover=null;this.draw();$('logoMode').classList.toggle('chosen',!useCv);$('cvMode').classList.toggle('chosen',useCv)}}
  this.canvas.onpointermove=e=>{this.hover=this.hit(e);this.pointer=[e.offsetX,e.offsetY];this.draw()};
  this.canvas.onpointerleave=()=>{this.hover=null;this.draw()};
  this.canvas.onclick=e=>{const hit=this.hit(e);if(hit&&hit.id!==this.active?.id)select(hit.id);else this.set(null)};
  new ResizeObserver(()=>this.draw()).observe(this.canvas);
 }
 coords(r,p,total=this.total){
  if(!p)return [r[total?'total_side_ft':'carry_side_ft']/3,r[total?'total_actual':'carry']];
  if(this.useCv&&Number.isFinite(r.cv_prediction))return [r[total?'cv_total_side_ft':'cv_carry_side_ft']/3,r[total?'cv_total_yd':'cv_prediction']];
  return [r[total?'best_total_side_ft':'best_carry_side_ft']/3,r[total?'best_total_yd':'best_prediction']];
 }
 missYd(r){const a=this.coords(r,false),b=this.coords(r,true);return Math.hypot(a[0]-b[0],a[1]-b[1])}
 inCohort(r){
  const cf=$('cohortFilter')?.value||'primary';
  if(cf==='primary')return Boolean(r.used_primary_model);
  if(cf==='missing')return !r.used_primary_model;
  return true;
 }
 inGolfer(r){
  const g=$('golfer')?.value||'All';
  return g==='All'||r.golfer===g;
 }
 matches(r){
  const frames=$('framesFilter').value;
  const lf=r.launch_frames_used||0;
  if(frames==='dense'&&lf<12||frames==='sparse'&&lf>=12)return false;
  const df=$('distanceFilter')?.value||'all';
  if(df==='lt70'&&!(r.carry<70))return false;
  if(df==='mid'&&!(r.carry>=70&&r.carry<130))return false;
  if(df==='ge130'&&!(r.carry>=130))return false;
  const mf=$('missFilter')?.value||'all';
  if(mf!=='all'){
   if(!r.used_primary_model)return false;
   const m=this.missYd(r);
   if(mf==='le10'&&m>10)return false;
   if(mf==='le20'&&m>20)return false;
   if(mf==='gt20'&&m<=20)return false;
   if(mf==='gt30'&&m<=30)return false;
  }
  return true;
 }
 hit(e){
  let best=10,found=null;
  for(const {a,b,r} of this.lines||[]){
   const dx=b[0]-a[0],dy=b[1]-a[1],u=Math.max(0,Math.min(1,((e.offsetX-a[0])*dx+(e.offsetY-a[1])*dy)/(dx*dx+dy*dy||1)));
   const d=Math.hypot(e.offsetX-a[0]-dx*u,e.offsetY-a[1]-dy*u);
   if(d<best){best=d;found=r}
  }
  return found;
 }
 draw(){
  const canvas=this.canvas,w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return;
  const ratio=window.devicePixelRatio||1;canvas.width=w*ratio;canvas.height=h*ratio;const c=canvas.getContext('2d');c.scale(ratio,ratio);
  const pts=this.shots.flatMap(r=>[this.coords(r,true),this.coords(r,false)]),extent=Math.max(60,...pts.map(p=>Math.abs(p[0]))),length=Math.max(200,...pts.map(p=>p[1]));
  const scale=Math.min((w-72)/(2*extent),(h-65)/length);const xy=([x,y])=>[w/2+x*scale,h-29-y*scale];
  c.fillStyle='#10221f';c.fillRect(0,0,w,h);
  for(let y=0;y<=length;y+=25){const yy=xy([0,y])[1];c.fillStyle=y%50?'#18352c':'#173128';c.fillRect(25,yy-25*scale,w-50,25*scale);c.strokeStyle='#335245';c.beginPath();c.moveTo(25,yy);c.lineTo(w-25,yy);c.stroke();if(y%50===0){c.fillStyle='#a1b9aa';c.font='11px monospace';c.fillText(y+' yd',9,yy-3)}}
  // Fairway boundary and target greens use the same yard scale as the endpoints.
  c.fillStyle='#3e725226';c.beginPath();
  for(const [i,p] of [[-44,0],[-35,55],[-43,105],[-30,165],[-34,length],[35,length],[29,138],[45,73],[39,0]].entries()){
   if(i)c.lineTo(...xy(p));else c.moveTo(...xy(p))}
  c.closePath();c.fill();c.strokeStyle='#52795e65';c.stroke();
  for(const [x,y] of [[-18,50],[23,85],[-24,115],[19,150],[-8,185]]){
   c.beginPath();c.ellipse(...xy([x,y]),8*scale,3*scale,-.15,0,Math.PI*2);c.fillStyle='#79a46e34';c.fill()}
  c.setLineDash([4,6]);c.beginPath();c.moveTo(w/2,20);c.lineTo(w/2,h-27);c.stroke();c.setLineDash([]);

  const circle=(p,rad,color)=>{c.beginPath();c.arc(...p,rad,0,2*Math.PI);c.fillStyle=color;c.fill()};
  const cohortRows=this.shots.filter(r=>this.inCohort(r)&&this.inGolfer(r));
  const entries=cohortRows.map(r=>{
   const ap=this.coords(r,false),bp=this.coords(r,true),a=xy(ap),b=r.used_primary_model?xy(bp):a;
   return {r,a,b,matched:this.matches(r)};
  });
  // Draw unmatched shots faintly in the background, then matched shots crisp on top
  this.lines=entries.filter(e=>e.matched);
  c.globalAlpha=.14;
  for(const {r,a,b} of entries.filter(e=>!e.matched)){
    if(r.used_primary_model){
      c.strokeStyle='#8fb0a6';c.lineWidth=1;c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke();circle(b,3.4,'#c39aff');
    }
    circle(a,3.4,'#6ce2ff');
  }
  c.globalAlpha=1;
  const matchedRows=[];
  for(const {r,a,b} of this.lines){
    if(r.used_primary_model){
      matchedRows.push(r);c.strokeStyle='#8fb0a6';c.lineWidth=1;c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke();circle(b,3.8,'#c39aff');
    }
    circle(a,3.8,'#6ce2ff');
  }
  const selected=this.lines.find(e=>e.r.id===this.active?.id);
  if(selected){
    const {a,b,r}=selected;c.strokeStyle='#ffe476';c.lineWidth=2;
    if(r.used_primary_model){c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke()}
    for(const p of r.used_primary_model?[a,b]:[a]){c.beginPath();c.arc(...p,6,0,Math.PI*2);c.stroke()}
  }
  c.globalAlpha=1;const r=this.hover;
  if(r){
   for(const pred of (r.used_primary_model?[false,true]:[false])){
    const [side,carry]=this.coords(r,pred,false),dir=r[pred?'best_launch_direction':'launch_direction']||0;
    c.beginPath();
    for(let i=0;i<=40;i++){
     const u=i/40;const p=xy([Math.tan(dir*Math.PI/180)*carry*u*(1-u)+side*u*u,carry*u]);
     if(i)c.lineTo(...p);else c.moveTo(...p);
    }
    if(this.total)c.lineTo(...xy(this.coords(r,pred)));
    c.strokeStyle=pred?'#d4b3ff':'#74eaff';c.lineWidth=2;c.stroke();
   }
   const a=this.coords(r,false),b=this.coords(r,true),tag=r.used_primary_model?'Primary model':'Missing sensing';
   $('mapTip').textContent=r.id+' · '+tag+'\nCarry '+fmt(r.best_prediction)+' / '+fmt(r.carry)+' yd\nLateral error '+fmt(b[0]-a[0])+' yd · 2D error '+fmt(Math.hypot(b[0]-a[0],b[1]-a[1]))+' yd';
   if(!r.used_primary_model)$('mapTip').textContent=r.id+' · TrackMan only · '+fmt(r.carry)+' yd carry';
   $('mapTip').style.left=Math.max(4,Math.min(w-230,this.pointer[0]+12))+'px';$('mapTip').style.top=Math.max(58,this.pointer[1]-20)+'px';
  }
  $('mapTip').hidden=!r;
  const metricLabel=this.total?'Total MAE':'Carry MAE';
  const box=$('mapCount');
  box.replaceChildren();
  const card=(cls,lbl,main,alt,sub)=>{
   const d=document.createElement('div');d.className='mapStat '+cls;
   const l=document.createElement('label');l.textContent=lbl;
   const p=document.createElement('div');p.className='pair';
   const s=document.createElement('strong');s.textContent=main;
   p.append(s);
   if(alt){const a=document.createElement('span');a.className='subVal';a.textContent=alt;p.append(a)}
   const sm=document.createElement('small');sm.textContent=sub;
   d.append(l,p,sm);box.append(d);
  };
  if(matchedRows.length){
   const distErrs=x=>this.total?Math.abs((x.best_total_yd??x.total_actual)-x.total_actual):Math.abs((x.best_prediction??x.carry)-x.carry);
   const errs=matchedRows.map(distErrs).sort((a,b)=>a-b);
   const mae=errs.reduce((s,v)=>s+v,0)/errs.length;
   const med=errs.length%2?errs[(errs.length-1)/2]:(errs[errs.length/2-1]+errs[errs.length/2])/2;
   const err2d=matchedRows.reduce((s,x)=>s+this.missYd(x),0)/matchedRows.length;

   const cvRows=matchedRows.filter(x=>Number.isFinite(x.cv_prediction));
   let cvMae=null,cvMed=null,cv2d=null;
   if(cvRows.length){
    const cErrs=cvRows.map(x=>this.total?Math.abs(x.cv_total_yd-x.total_actual):Math.abs(x.cv_prediction-x.carry)).sort((a,b)=>a-b);
    cvMae=cErrs.reduce((s,v)=>s+v,0)/cErrs.length;
    cvMed=cErrs.length%2?cErrs[(cErrs.length-1)/2]:(cErrs[cErrs.length/2-1]+cErrs[cErrs.length/2])/2;
    cv2d=cvRows.reduce((s,x)=>s+(this.total
      ?Math.hypot(x.cv_total_yd-x.total_actual,(x.cv_total_side_ft-x.total_side_ft)/3)
      :Math.hypot(x.cv_prediction-x.carry,(x.cv_carry_side_ft-x.carry_side_ft)/3)),0)/cvRows.length;
   }
   card('', 'Shots in Filter', `${this.lines.length} shown`, `${matchedRows.length} scored`, 'Primary model + TrackMan paired');
   const showCv=this.useCv&&cvMae!==null;
   const pick=(lVal,cVal)=>[
    showCv?`${cVal.toFixed(1)} yd`:`${lVal.toFixed(1)} yd`,
    cvMae!==null?(showCv?`LOGO ${lVal.toFixed(1)} yd`:`5-Fold CV ${cVal.toFixed(1)} yd`):null,
    cvMae!==null?(showCv?'5-Fold Stratified CV · vs Leave-One-Golfer-Out':'Leave-One-Golfer-Out · vs 5-Fold Stratified CV'):'Leave-One-Golfer-Out'
   ];
   card('violet', metricLabel, ...pick(mae, cvMae));
   card('sky', 'Median Error', ...pick(med, cvMed));
   card('violet', 'Mean 2D Error', ...pick(err2d, cv2d));
  }else{
   card('', 'Shots in Filter', `${this.lines.length} shown`, '0 scored', 'No paired predictions in current filter');
  }

  this.read();
 }
 set(r){this.active=r;this.draw();this.read()}
 read(){
  const r=this.active;
  for(const b of document.querySelectorAll('#map aside [data-go]'))b.disabled=!r;
  if(!r){
   $('mapName').textContent='No shot selected';
   const msg=document.createElement('p');msg.className='sub';msg.textContent='Click any shot on the map to inspect its carry, lateral miss, and links.';
   $('mapRead').replaceChildren(msg);
   return;
  }
  $('mapName').textContent=r.id.replaceAll('_',' / ');
  const a=this.coords(r,false),b=this.coords(r,true);
  $('mapRead').replaceChildren();
  const rows=[
   ['Model path',r.used_primary_model?'Primary launch':'Missing sensing'],
   ['TrackMan carry',fmt(r.carry)+' yd'],
   ['Predicted (LOGO)',fmt(r.best_prediction)+' yd'],
   ['Predicted (5-Fold CV)',fmt(r.cv_prediction)+' yd'],
   ['Lateral error',r.used_primary_model?fmt(b[0]-a[0])+' yd':'—'],
   ['2D error',r.used_primary_model?fmt(Math.hypot(b[0]-a[0],b[1]-a[1]))+' yd':'—']
  ];
  for(const [k,v] of rows){
   const div=document.createElement('div');div.className='readout';div.textContent=k;
   const bold=document.createElement('b');bold.textContent=v;div.append(bold);$('mapRead').append(div);
  }
 }
}
