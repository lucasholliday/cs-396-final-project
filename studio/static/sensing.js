const $=id=>document.getElementById(id);
const NS='http://www.w3.org/2000/svg';
function shape(root,tag,attrs){
  const el=document.createElementNS(NS,tag);
  for(const [key,value] of Object.entries(attrs))el.setAttribute(key,value);
  root.append(el);return el;
}
function paragraph(root,text){const p=document.createElement('p');p.textContent=text;root.append(p)}
function el(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n}
function metaItem(cls,strong,rest){const s=el('span',cls);const b=el('b',null,strong);s.append(b,' '+rest);return s}
function tile(root,cls,label,val,sub,explainBox,explainText){
  const box=el('div','statTile '+cls);
  const lbl=el('label',null);lbl.append(el('span',null,label));
  if(explainText)lbl.append(el('span',null,'?'));
  box.append(lbl,el('strong',null,val));
  if(sub)box.append(el('small',null,sub));
  if(explainBox && explainText){
    box.tabIndex=0;
    explainBox._tiles=explainBox._tiles||[];
    explainBox._tiles.push(box);
    const show=()=>{
      for(const sib of explainBox._tiles)sib.classList.remove('active');
      box.classList.add('active');
      explainBox.replaceChildren(el('b',null,label+' — How it’s calculated'),document.createTextNode(explainText));
    };
    box.onpointerenter=box.onfocus=box.onclick=show;
  }
  root.append(box);
  return box;
}
let request=0;
export async function showDetails(row){
  const ticket=++request,video=$('nativeClip'),ink=$('nativeInk'),plot=$('pathPlot'),math=$('math'),signals=$('signals');
  for(const el of [ink,plot,math,signals])el.replaceChildren();
  $('detailName').textContent=row.session+' · '+row.id;
  $('support').textContent='Loading shot evidence…';
  video.ontimeupdate=video.onseeked=null;
  const native=row.native;
  video.pause();$('ballFrame').textContent='';
  for(const id of ['ballNext','ballPrev','firstBall'])$(id).disabled=true;
  const track=row.ball_track||[];
  try{
    const response=await fetch('/api/evidence/'+row.id);
    if(!response.ok)throw Error('Shot evidence unavailable');
    const evidence=await response.json();if(ticket!==request)return;
    const timing=evidence.full_review||native;
    video.src=native?'/api/native/'+row.id+(evidence.full_review?'?full=true':''):row.input_url;
    const used=row.live&&Number.isFinite(row.best_prediction)?track.filter(p=>p.playback_s>row.departure_interval.lower_s&&p.playback_s-row.departure_interval.lower_s<=.15):row.used_primary_model?evidence.points:[];
    const selected=new Set(used.map(p=>p.frame));
    const points=[...new Map([...track,...used].map(p=>[p.frame,p])).values()].sort((a,b)=>a.playback_s-b.playback_s);
    const [x,y,w,h]=native?.crop||[0,0,1080,1920];
    const box=[x,y,w,h].join(' ');
    plot.setAttribute('viewBox',box);ink.setAttribute('viewBox',evidence.full_review||!native?'0 0 1080 1920':box);
    function trace(el,end){
      el.replaceChildren();let prev;
      for(const p of points){
        if(p.playback_s>end)break;
        const color=selected.has(p.frame)?'#51e2a4':'#ffd05e';
        if(prev&&p.playback_s-prev.playback_s<=.035)shape(el,'line',{x1:prev.x,y1:prev.y,x2:p.x,y2:p.y,stroke:color,'stroke-width':4});
        shape(el,'circle',{cx:p.x,cy:p.y,r:4,fill:color});prev=p;
      }
    }
    trace(plot,Infinity);
    const ball=shape(plot,'circle',{r:h*.014,fill:'white',stroke:'#17252a','stroke-width':h*.003,visibility:'hidden'});
    function moveBall(t,detected){
      let position=detected;
      if(!position){
        const nextIndex=points.findIndex(point=>point.playback_s>t);
        const a=points[nextIndex-1],b=points[nextIndex];
        if(a&&b&&b.playback_s-a.playback_s<=.035){
          const fraction=(t-a.playback_s)/(b.playback_s-a.playback_s);
          position={x:a.x+(b.x-a.x)*fraction,y:a.y+(b.y-a.y)*fraction};
        }
      }
      ball.setAttribute('visibility',position?'visible':'hidden');
      if(position){
        ball.setAttribute('cx',position.x);
        ball.setAttribute('cy',position.y);
      }
    }
    const times=timing?.review_pts||[],source=timing?.source_pts||[];
    const frameAt=time=>{
      let lo=0,hi=times.length;
      while(lo<hi){const mid=(lo+hi)>>1;if(times[mid]<=time+.00001)lo=mid+1;else hi=mid}
      return Math.max(0,lo-1);
    };
    const first=points[0];
    $('firstBall').disabled=!first;
    $('firstBall').onclick=()=>{
      if(!first)return;
      video.pause();
      const i=source.reduce((best,t,j)=>Math.abs(t-first.playback_s)<Math.abs(source[best]-first.playback_s)?j:best,0);
      video.currentTime=source.length?times[i]+.00002:Math.max(0,first.playback_s-row.start);
    };
    video.defaultPlaybackRate=video.playbackRate=Number($('ballRate').value);
    $('ballRate').onchange=()=>{video.playbackRate=Number($('ballRate').value)};
    function paint(time=video.currentTime){
      const index=frameAt(time),t=source[index]??row.start+time;
      const tolerance=source.length?Math.min(.002,(source[index+1]-t||.004)/2):.5/row.fps;
      const p=points.find(point=>Math.abs(point.playback_s-t)<=tolerance);
      moveBall(t,p);
      ink.replaceChildren();
      if($('showDot').checked && !(t>=row.ball_motion_stop?.first_dropped_s)){
        const trail=track.filter(o=>o.playback_s>=t-.25 && o.playback_s<=t+.003);
        const tip=trail.at(-1);
        if(tip && t-tip.playback_s<=.035){
          for(let j=1;j<trail.length;j++){
            const a=trail[j-1],b=trail[j];
            if(b.playback_s-a.playback_s>.035)continue;
            const u=j/trail.length;
            shape(ink,'line',{x1:a.x,y1:a.y,x2:b.x,y2:b.y,stroke:'#ffce6b',
              'stroke-opacity':.3+.7*u,'stroke-width':1.5+2*u,'stroke-linecap':'round','vector-effect':'non-scaling-stroke'});
          }
          if(Math.abs(t-tip.playback_s)<.025){
            const scale=ink.getScreenCTM()?.a||1;
            shape(ink,'circle',{cx:tip.x,cy:tip.y,r:4.5/scale,fill:'#fff6c9'});
            shape(ink,'circle',{cx:tip.x,cy:tip.y,r:6/scale,fill:'none',stroke:'#ffce6b','stroke-width':1.5,'vector-effect':'non-scaling-stroke'});
          }
        }
      }
      $('ballFrame').textContent=p?'Detection '+p.frame+' · '+(selected.has(p.frame)?'model input':'tracking only'):'No detection on this frame';
    }
    video.ontimeupdate=video.onseeked=()=>paint();$('showDot').onchange=()=>paint();
    for(const [id,step] of [['ballPrev',-1],['ballNext',1]]){
      $(id).disabled=false;$(id).onclick=()=>{
        video.pause();const i=Math.max(0,Math.min(times.length-1,frameAt(video.currentTime)+step));
        video.currentTime=times.length?times[i]+.00002:Math.max(0,video.currentTime+step/row.fps);
      };
    }
    if(video.requestVideoFrameCallback){
      const frame=(_,info)=>{if(ticket!==request)return;paint(info.mediaTime);video.requestVideoFrameCallback(frame)};
      video.requestVideoFrameCallback(frame);
    }
    const extra=points.filter(p=>!selected.has(p.frame)).length;
    const g=evidence.geometry||{};
    const sup=$('support');
    sup.replaceChildren(
      metaItem('cam',String(used.length),'model input'),
      metaItem(null,String(points.length),'total frames'),
      metaItem(null,Number.isFinite(g.proj_fit_rmse)?(g.proj_fit_rmse*1920).toFixed(1)+' px':'—',Number.isFinite(g.proj_fit_rmse)?'fit RMSE':extra+' tracking only')
    );
    paint();

    // --- Sensor Fusion Pipeline (#math): Model 1 Carry (2 features) | Models 2 & 3 Flight & Curve | Output ---
    const pipe=el('div','pipeGrid');
    math.append(pipe);

    // Column 1: Model 1 — Flat Carry (Random Forest, 2 features only)
    const s1=el('section','pipeStage');
    s1.append(el('div','stageTag','Model 1 · Flat Carry (Random Forest)'),el('h3','stageTitle','Uses only 2 camera features'));
    const carryTiles=el('div','statTiles');
    const explain1=el('div','featureExplain');
    s1.append(carryTiles,explain1);
    if(Number.isFinite(g.proj_vy)){
      const t1=tile(carryTiles,'cam','Vertical Rate (vy)',(g.proj_vy*1920).toFixed(0)+' px/s','Launch measurement',explain1,
        'Computed by fitting Δy(t) = vy·(t+τ) / (1 + d·(t+τ)) across the green ball detections in the first 150 ms after impact. It captures the ball’s initial upward pixel speed before perspective foreshortening slows its apparent rise.');
      tile(carryTiles,'cam','Depth Rate',g.proj_depth_rate.toFixed(2)+'/s','Launch measurement',explain1,
        'Estimated from the denominator term (1 + d·(t+τ)) of the same projective curve fit. As the ball flies away from the camera downrange, perspective shrinks its apparent pixel motion at rate d.');
      if(t1)t1.click();
    }else{
      tile(carryTiles,'cam','Carry Inputs','—','No valid launch fit',explain1,
        'No clean projective launch fit could be recovered from the early ball detections for this swing.');
    }

    const space=evidence.svr_space||[];
    if(space.length && Number.isFinite(g.proj_vy)){
      const xs=space.map(p=>p.depth).concat([g.proj_depth_rate]),ys=space.map(p=>p.vy).concat([g.proj_vy]);
      const minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);
      const sx=v=>36+(v-minX)/((maxX-minX)||1)*244,sy=v=>132-(v-minY)/((maxY-minY)||1)*106;
      const msvg=shape(s1,'svg',{class:'pipeSvg',viewBox:'0 0 300 156',role:'img','aria-label':'2D SVR feature space'});
      shape(msvg,'line',{x1:36,x2:280,y1:132,y2:132,stroke:'#2b404b'});
      shape(msvg,'line',{x1:36,x2:36,y1:18,y2:132,stroke:'#2b404b'});
      shape(msvg,'text',{x:40,y:15,fill:'#8ea6ab','font-size':9}).textContent='proj_vy (upward rate) ↑';
      shape(msvg,'text',{x:280,y:148,fill:'#8ea6ab','font-size':9,'text-anchor':'end'}).textContent='proj_depth_rate (shrink) →';
      for(const p of space){
        const col=p.carry>=125?'#ffd05e':p.carry>=90?'#51e2a4':'#38bdf8';
        shape(msvg,'circle',{cx:sx(p.depth),cy:sy(p.vy),r:3.3,fill:col,'fill-opacity':.72});
      }
      const cx=sx(g.proj_depth_rate),cy=sy(g.proj_vy);
      shape(msvg,'line',{x1:cx,x2:cx,y1:18,y2:132,stroke:'#c39aff','stroke-opacity':.4,'stroke-dasharray':'3 3'});
      shape(msvg,'line',{x1:36,x2:280,y1:cy,y2:cy,stroke:'#c39aff','stroke-opacity':.4,'stroke-dasharray':'3 3'});
      shape(msvg,'circle',{cx,cy,r:9,fill:'none',stroke:'#c39aff','stroke-width':2});
      shape(msvg,'circle',{cx,cy,r:4.5,fill:'#ffffff',stroke:'#c39aff','stroke-width':2});
      shape(msvg,'text',{x:Math.min(cx+11,235),y:Math.max(cy-7,24),fill:'#e7d4ff','font-size':10,'font-weight':'bold'}).textContent='This shot';
      s1.append(el('p','pipeCaption','Training swings colored by carry (blue <90 · green 90–125 · gold 125+ yd). Random Forest splits this 2D space into carry regions using 150 trees.'));
    }
    if(row.used_primary_model && Number.isFinite(row.best_prediction)){
      const kb=el('div','kernelBox');
      kb.append(el('div','kernelRow','150 decision trees · min_samples_leaf = 3 (LOGO fold)'));
      const eq=el('div','kernelEq');
      const d1=el('div'),op1=el('div','op','+'),d2=el('div'),op2=el('div','op','→'),d3=el('div');
      d1.append(el('small',null,'Vertical Rate'),el('strong',null,(g.proj_vy*1920).toFixed(0)+' px/s'));
      d2.append(el('small',null,'Depth Rate'),el('strong',null,g.proj_depth_rate.toFixed(2)+'/s'));
      d3.append(el('small',null,'Carry Pred'),el('strong',null,row.best_prediction.toFixed(1)+' yd'));
      d3.querySelector('strong').style.color='#d5aaff';
      eq.append(d1,op1,d2,op2,d3);kb.append(eq);s1.append(kb);
    }
    pipe.append(s1);

    // Column 2: Models 2 & 3 — Speed, Direction & Curve
    const s2=el('section','pipeStage');
    s2.append(el('div','stageTag','Models 2 & 3 · Flight & Curve'),el('h3','stageTitle','Speed, direction & club-gyro curve'));
    const explain2=el('div','featureExplain');
    explain2.append(el('b',null,'Hover any feature'),document.createTextNode('See how camera angles and club gyro features feed speed, direction, and curve.'));

    s2.append(el('div','groupLabel','Speed, Angle & Direction · Camera'));
    const camTiles=el('div','statTiles');
    s2.append(camTiles);
    if(Number.isFinite(g.proj_vy)){
      const vx=g.proj_vx*1080,vy=g.proj_vy*1920;
      const t2=tile(camTiles,'cam','Image Speed',Math.hypot(vx,vy).toFixed(0)+' px/s','Feeds Ball Speed & Total',explain2,
        'Calculated as √(vx² + vy²) from the horizontal and vertical pixel velocities at impact. Combined with vertical and depth rates, it feeds the Ball Speed, Launch Angle, and Rollout models.');
      tile(camTiles,'cam','Image Angle',(Math.atan2(vx,vy)*180/Math.PI).toFixed(1)+'°','Feeds Launch Dir & Side',explain2,
        'Calculated as atan2(vx, vy) in degrees from vertical (positive = right, negative = left). This sets the starting horizontal direction for Launch Direction and Carry Side.');
      if(t2)t2.click();
    }else{
      tile(camTiles,'cam','Camera Geometry','—','No valid launch fit',explain2,
        'No clean projective launch fit could be recovered from the early ball detections for this swing.');
    }

    const cm=row.club_fusion?.metrics;
    if(cm){
      s2.append(el('div','groupLabel','Curve & Dispersion · Camera + Club Gyro'));
      const imuTiles=el('div','statTiles');
      s2.append(imuTiles);
      tile(imuTiles,'imu','Roll Ratio',Number(cm.roll_ratio_mean).toFixed(2),'Feeds Curve & Carry Side',explain2,
        'Mean fraction of total 3D angular velocity occurring around the club shaft axis during the −80 to −15 ms pre-impact green window. Combined with camera direction, it predicts fade/draw curve.');
      tile(imuTiles,'imu','Closure Ratio',Number(cm.roll_closure_ratio).toFixed(2),'Feeds Curve (face rate)',explain2,
        'Measures how rapidly shaft-axis roll (face rotation) changes across the −80 to −15 ms pre-impact window. Faster closure indicates the clubface is shutting through impact.');
    }
    s2.append(explain2);

    if(Number.isFinite(g.proj_vy) && used.length>=2){
      const t0=evidence.seed?.playback_s??used[0].playback_s,y0=evidence.seed?.y??used[0].y;
      const pts=used.map(p=>({t:(p.playback_s-t0)*1000,dy:y0-p.y}));
      const maxT=Math.max(150,...pts.map(p=>p.t)),maxY=Math.max(20,...pts.map(p=>p.dy))*1.12;
      const px=t=>38+t/maxT*250,py=dy=>106-dy/maxY*86;
      const fsvg=shape(s2,'svg',{class:'pipeSvg',viewBox:'0 0 300 124',role:'img','aria-label':'Projective launch fit curve'});
      shape(fsvg,'line',{x1:38,x2:288,y1:106,y2:106,stroke:'#2b404b'});
      shape(fsvg,'line',{x1:38,x2:38,y1:14,y2:106,stroke:'#2b404b'});
      shape(fsvg,'text',{x:42,y:16,fill:'#8ea6ab','font-size':9}).textContent='Vertical rise (px) vs time (ms)';
      shape(fsvg,'text',{x:286,y:118,fill:'#8ea6ab','font-size':9,'text-anchor':'end'}).textContent=Math.round(maxT)+' ms';
      const shift=g.proj_shift||0,vy=g.proj_vy*1920,dr=g.proj_depth_rate||0;
      const evalY=dt=>vy*(dt+shift)/(1+dr*(dt+shift));
      const curvePts=[];
      for(let i=0;i<=24;i++){const dt=(maxT/1000)*(i/24);curvePts.push(px(dt*1000).toFixed(1)+','+py(Math.max(0,evalY(dt))).toFixed(1))}
      shape(fsvg,'polyline',{points:curvePts.join(' '),fill:'none',stroke:'#51e2a4','stroke-width':2.2});
      for(const p of pts)shape(fsvg,'circle',{cx:px(p.t),cy:py(p.dy),r:3.2,fill:'#dffef0',stroke:'#133326','stroke-width':1});
      s2.append(el('p','pipeCaption','Projective fit Δy(t) = vy·(t+τ) / (1 + d·(t+τ)) through the '+used.length+' green detections extracts vy, vx, and depth rate.'));
    }

    if(row.used_primary_model && Number.isFinite(row.best_total_yd)){
      const rb=el('div','kernelBox');
      const roll=row.best_total_yd-row.best_prediction;
      rb.append(el('div','kernelRow','Carry + predicted rollout = Total distance'));
      const eq=el('div','kernelEq');
      const d1=el('div'),op1=el('div','op','+'),d2=el('div'),op2=el('div','op','='),d3=el('div');
      d1.append(el('small',null,'Carry'),el('strong',null,row.best_prediction.toFixed(1)+' yd'));
      d2.append(el('small',null,'Rollout'),el('strong',null,roll.toFixed(1)+' yd'));
      d3.append(el('small',null,'Total Pred'),el('strong',null,row.best_total_yd.toFixed(1)+' yd'));
      d3.querySelector('strong').style.color='#d5aaff';
      eq.append(d1,op1,d2,op2,d3);rb.append(eq);s2.append(rb);
    }
    pipe.append(s2);

    // Column 3: Final Prediction vs TrackMan Truth
    const s3=el('section','pipeStage');
    s3.append(el('div','stageTag','Output · Radar Check'),el('h3','stageTitle','Model predictions vs. TrackMan'));
    if(!row.used_primary_model){
      const wb=el('div','withheldBanner');
      wb.append(el('strong',null,'Prediction Withheld (No Fallback)'),el('span',null,row.fallback_reason||row.model_source));
      s3.append(wb);
    }
    const list=el('div','scoreList');
    const hdr=el('div','scoreRow head');
    hdr.append(el('span',null,'Metric'),el('span',null,'Model'),el('span',null,'TrackMan'),el('span','delta','Diff'));
    list.append(hdr);
    const metrics=[
      ['Flat Carry',row.best_prediction,row.carry,' yd',1],
      ['Total Dist',row.best_total_yd,row.total_actual,' yd',1],
      ['Ball Speed',row.best_ball_speed,row.ball_speed,' mph',1],
      ['Launch Angle',row.best_launch_angle,row.launch,'°',1],
      ['Launch Dir',row.best_launch_direction,row.launch_direction,'°',1],
      ['Curve',row.best_curve_ft,row.curve_ft,' ft',1],
    ];
    for(const [name,pred,truth,unit,dec] of metrics){
      const r=el('div','scoreRow');
      const pTxt=row.used_primary_model&&Number.isFinite(pred)?pred.toFixed(dec)+unit:'—';
      const tTxt=Number.isFinite(truth)?truth.toFixed(dec)+unit:'—';
      let dTxt='—',dCls='delta';
      if(row.used_primary_model&&Number.isFinite(pred)&&Number.isFinite(truth)){
        const diff=pred-truth;
        dTxt=(diff>=0?'+':'')+diff.toFixed(dec)+unit;
        if(name==='Flat Carry')dCls+=Math.abs(diff)<=10?' good':Math.abs(diff)<=20?' mid':'';
      }
      r.append(el('span','lbl',name),el('span','pred',pTxt),el('span','truth',tTxt),el('span',dCls,dTxt));
      list.append(r);
    }
    s3.append(list);
    pipe.append(s3);

    // --- Club Sensor Card (#signals) ---
    const names=['Address','Backswing','Top','Downswing','Contact','End of follow-through'];
    const phases=row.telemetry.phases.map((phase,i)=>({name:names[i],t:phase.seconds-row.telemetry.phases[4].seconds}));
    const start=phases[0].t,end=phases.at(-1).t,span=end-start;
    const samples=evidence.samples.filter(s=>s[0]>=start&&s[0]<=end);
    if(!samples.length){
      const wb=el('div','withheldBanner');
      wb.append(el('strong',null,'Club IMU Unavailable'),el('span',null,'No aligned club samples for this swing.'));
      signals.append(wb);
      return;
    }
    const key=document.createElement('div'),read=document.createElement('output'),cursors=[];
    key.className='sensorPhases';signals.append(key);
    const chartX=t=>10+(t-start)/span*380;
    function inspect(time,label){
      if(time<samples[0][0]-.02||time>samples.at(-1)[0]+.02){
        for(const cursor of cursors)cursor.setAttribute('visibility','hidden');
        read.textContent=(label?label+' · ':'')+'Outside recorded club coverage';
        return;
      }
      for(const cursor of cursors)cursor.setAttribute('visibility','visible');
      const [t,gv,a]=samples.reduce((best,s)=>Math.abs(s[0]-time)<Math.abs(best[0]-time)?s:best);
      for(const cursor of cursors){cursor.setAttribute('x1',chartX(t));cursor.setAttribute('x2',chartX(t))}
      const ms=Math.round(t*1000);
      read.textContent=(label?label+' · ':'')+Math.abs(ms)+' ms '+(ms<0?'before':'after')+' peak · '+gv.toFixed(1)+' °/s · '+a.toFixed(1)+' g';
    }
    phases.forEach((phase,i)=>{
      const button=document.createElement('button');button.textContent=(i+1)+' '+phase.name;
      button.onclick=()=>inspect(phase.t,phase.name);key.append(button);
    });
    signals.append(read);
    const meta=el('div','metaStrip');
    meta.append(metaItem('cam','−80 to −15 ms','active gyro window'),metaItem('warn','Accel','excluded (impact saturation)'));
    signals.append(meta);
    for(const [index,name,unit] of [[1,'Gyroscope','°/s'],[2,'Accelerometer','g']]){
      const axis=evidence.axis_limits?.[index-1];
      const flagged=samples.filter(s=>s[index+2]);
      const max=Math.max(...samples.map(s=>s[index])),y=v=>94-v/(Math.max(max,axis||0)||1)*82;
      const hd=el('div','clubChartHead');
      hd.append(el('strong',null,name),el('span',null,'Peak '+max.toFixed(1)+' '+unit+(flagged.length?' · '+flagged.length+' near-limit':'')));
      signals.append(hd);
      const svg=shape(signals,'svg',{viewBox:'-10 0 430 118',role:'img','aria-label':name+' over the full swing with six numbered checkpoints'});
      shape(svg,'rect',{x:chartX(-.08),y:0,width:chartX(-.015)-chartX(-.08),height:94,fill:'#49976a','fill-opacity':.55});
      phases.forEach((phase,i)=>{
        shape(svg,'line',{x1:chartX(phase.t),x2:chartX(phase.t),y1:5,y2:94,stroke:'#91a5aa','stroke-opacity':.5,'stroke-dasharray':'2 4'});
        shape(svg,'text',{x:chartX(phase.t),y:i===3?118:104,fill:'#e4efeb','font-size':10,'text-anchor':'middle'}).textContent=i+1;
      });
      const point=event=>{
        const transform=svg.getScreenCTM();if(!transform)return;
        const local=new DOMPoint(event.clientX,event.clientY).matrixTransform(transform.inverse());
        inspect(start+(local.x-10)*span/380);
      };
      svg.onpointermove=svg.onpointerdown=point;
      if(axis){
        shape(svg,'line',{x1:10,x2:390,y1:y(axis),y2:y(axis),stroke:'#d5dfdf','stroke-dasharray':'5 4'});
        shape(svg,'text',{x:12,y:y(axis)+12,fill:'#e6eded','font-size':10}).textContent='Limit ±'+axis+' '+unit;
      }
      shape(svg,'polyline',{points:samples.map(s=>chartX(s[0])+','+y(s[index])).join(' '),fill:'none',stroke:index===1?'#72dcff':'#f3c977','stroke-width':2});
      for(const s of flagged)shape(svg,'circle',{cx:chartX(s[0]),cy:y(s[index]),r:2.4,fill:'#ff8077'});
      cursors.push(shape(svg,'line',{y1:2,y2:94,stroke:'white','stroke-opacity':.8}));
    }
    inspect(-.0475,'Inside green window');
  }catch(error){if(ticket===request)$('support').textContent=error.message}
}
