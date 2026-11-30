// Video and ink share a single rect in the native 540 × 960 review coordinates.
const NS='http://www.w3.org/2000/svg';
export function drawCoach(row,phase,report,focus=0){
  const stage=document.getElementById('filmStage'),svg=document.getElementById('inkLayer'),video=document.getElementById('pfVideo');
  svg.replaceChildren();
  if(!row||!stage.clientWidth||!stage.clientHeight)return;
  const zoom=document.getElementById('crop').getAttribute('aria-pressed')==='true';
  const W=stage.clientWidth,H=stage.clientHeight;
  const scale=Math.min(W/540,H/(zoom?730:960));
  const left=(W-scale*540)/2,top=(H-scale*(zoom?730:960))/2-(zoom?scale*137:0);
  for(const e of [video,svg])Object.assign(e.style,{width:540*scale+'px',height:960*scale+'px',left:left+'px',top:top+'px'});
  if(document.getElementById('poseLines').checked){
    const pose=row.landmarks[Math.round(video.currentTime*row.fps)]||[];
    for(const [i,j] of [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28],[27,31],[28,32]]){
      const a=pose[i],b=pose[j];
      if(a&&b&&Math.min(a[3],b[3])>.45)line([540*a[0],960*a[1]],[540*b[0],960*b[1]],'#8bbacb',2);
    }
  }
  if(!document.getElementById('ink').checked||phase===6)return;
  const m=row.telemetry.marks,g=m.guide,frame=Math.round(video.currentTime*row.fps);
  const card=report?.phases[phase]?.tools?.[focus];
  const check=row.telemetry.phases[phase]?.frame;
  const atCheckpoint=card&&check!==undefined&&Math.abs(frame-check)<=1;
  function add(tag,attrs){const el=document.createElementNS(NS,tag);for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);svg.append(el);return el}
  function line(a,b,color,width,dash){add('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:color,'stroke-width':width,'stroke-linecap':'round','stroke-dasharray':dash||'none'})}
  if(g&&((frame>0&&frame<=row.telemetry.phases[2].frame)||(atCheckpoint&&card.kind==='plane'))){
    const extend=(a,b)=>[a[0]+(b[0]-a[0])*(132-a[1])/(b[1]-a[1]),132];
    const low=extend(g.hosel,g.grip),high=extend(g.toe,g.shoulder);
    add('polygon',{points:[g.hosel,low,high,g.toe].map(p=>p.join(',')).join(' '),fill:'#7cd8fc','fill-opacity':.12});
    line(g.hosel,low,'#9ae8ff',2.3);line(g.toe,high,'#9ae8ff',2.3,'8 5');
  }
  if(!atCheckpoint)return;
  for(const [index,path] of card.paths.entries()){
    const reference=(card.kind==='posture'||card.kind==='hip')&&index===0;
    const color=reference?'#dcecff':card.kind==='body'?'#83efc4':'#ffda66';
    for(let j=1;j<path.length;j++)line(path[j-1],path[j],color,reference?2.5:3.5,reference?'6 5':undefined);
    if(card.kind==='body')for(const pt of path)add('circle',{cx:pt[0],cy:pt[1],r:4,fill:color});
  }
  function callout(point,label){
    const width=label.length*6.8+18;
    const x=point[0]+32+width<530?point[0]+32:Math.max(6,point[0]-width-30);
    const y=Math.max(150,Math.min(815,point[1]-43));
    line(point,[x>point[0]?x:x+width,y+12],'#ffe8a1',1.4);
    add('rect',{x,y,width,height:23,rx:4,fill:'#142323','fill-opacity':.95});
    add('text',{x:x+8,y:y+16,fill:'#fff1cf','font-size':12,'font-weight':650}).textContent=label;
  }
  if(card.kind==='face_direction' && m.head_impact){
    const [x,y]=card.anchor;
    if(g){
      const [tx,ty]=g.toe;
      const length=Math.hypot(tx-x,ty-y)||1,spread=length*.10;
      const nx=(ty-y)/length*spread,ny=(x-tx)/length*spread;
      const baseA=[tx+nx,ty+ny],baseB=[tx-nx,ty-ny];
      add('polygon',{points:[[x,y],baseA,baseB].map(p=>p.join(',')).join(' '),
        fill:'#a2ffca','fill-opacity':.23,stroke:'#a2ffca','stroke-opacity':.7,'stroke-width':1.6});
      add('circle',{cx:x,cy:y,r:3,fill:'#c7ffe4'});
    }
  }
  if(card.kind==='head'){
    for(const [p,opening] of [[m.head_start,true],[m.head_impact,false]])if(p)
      add('circle',{cx:p[0],cy:p[1],r:p[2],fill:'none',stroke:opening?'#f5f4e3':'#ffd361','stroke-width':3,'stroke-dasharray':opening?'5 5':'none'});
  }
  if(card.anchor)callout(card.anchor,card.overlay);
}
