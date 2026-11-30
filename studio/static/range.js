const el=id=>document.getElementById(id);
export class RangeView{
 constructor(){
  this.rig=new window.SwingRange(el('rangeCanvas'));this.video=el('rangeVideo');this.t=0;this.playing=false;
  if(!this.rig.ready){el('sceneError').textContent='WebGL unavailable. The swing camera and analysis tabs are available.';return}
  const rig=this.rig, inherited=rig.frameCamera.bind(rig);
  const canvas=el('rangeCanvas'),offset=new THREE.Vector3(),keys=new Set();
  let turn=0,pitch=0,panScale=.01;
  const up=new THREE.Vector3(0,1,0);
  rig.panDrag=(dx,dy,shift)=>{
    if(!el('roam').checked)return;
    if(shift){
      offset.y+=dy*panScale;
      offset.addScaledVector(new THREE.Vector3().setFromMatrixColumn(rig.camera.matrixWorld,0),-dx*panScale);
    }else{
      turn-=dx*.005;
      pitch-=dy*.004;
    }
  };
  el('centerline').onchange=()=>{rig.centerline.visible=el('centerline').checked};
  el('centerline').onchange();
  canvas.tabIndex=0;
  for(const type of ['wheel','pointerdown','gesturestart','gesturechange','gestureend']){
    canvas.addEventListener(type,event=>{
      if(!el('roam').checked)event.stopImmediatePropagation();
      else if(type==='pointerdown')canvas.focus({preventScroll:true});
    },{capture:true});
  }
  canvas.onkeydown=e=>{
    if(el('roam').checked&&'wasdqe'.split('').includes(e.key.toLowerCase())){keys.add(e.key.toLowerCase());e.preventDefault()}
  };
  canvas.onkeyup=e=>keys.delete(e.key.toLowerCase());canvas.onblur=()=>keys.clear();
  rig.frameCamera=()=>{
    inherited();
    const cam=rig.camera,aspect=cam.aspect;
    if(rig.cameraMode==='range'){
      const depth=5.6,aimX=rig.ballOrigin.x-.064*depth*aspect;
      cam.position.set(rig.ballOrigin.x,1.65,rig.ballOrigin.z+depth);
      cam.lookAt(aimX,1.91,rig.ballOrigin.z);
      panScale=.006/cam.zoom;
    }else if(rig.cameraMode==='side_wide'){
      // Include the full target range, independent of this shot's carry.
      const target=new THREE.Vector3(0,31,-84);
      const distance=Math.max(160,425/aspect);
      cam.position.copy(target).addScaledVector(new THREE.Vector3(.96,.285,.23).normalize(),distance);
      cam.lookAt(target);
      rig.scene.fog.near=distance+65;rig.scene.fog.far=distance+280;
      if(cam.far<distance+300){cam.far=distance+300;cam.updateProjectionMatrix()}
      panScale=distance*.001/cam.zoom;
    }else panScale=.025/cam.zoom;
    cam.rotateOnWorldAxis(up,turn);
    const ahead=cam.getWorldDirection(new THREE.Vector3());
    const basePitch=Math.asin(THREE.MathUtils.clamp(ahead.y,-1,1));
    pitch=THREE.MathUtils.clamp(pitch,-Math.PI*.48-basePitch,Math.PI*.48-basePitch);
    cam.rotateX(pitch);
    ahead.y=0;ahead.normalize();
    const right=ahead.clone().cross(rig.camera.up),step=Math.min(this.dt||0,.08)*6;
    offset.addScaledVector(ahead,step*(keys.has('w')-keys.has('s'))).addScaledVector(right,step*(keys.has('d')-keys.has('a')));
    offset.y=Math.max(.35-cam.position.y,offset.y+step*.5*(keys.has('e')-keys.has('q')));
    rig.camera.position.add(offset);rig.camera.updateMatrixWorld();
  };
  el('camera').onchange=()=>{turn=0;pitch=0;offset.set(0,0,0);rig.cameraMode=el('camera').value;rig.dragYaw=rig.cameraMode==='side_wide'?1.22:rig.cameraMode==='range'?-.083:0;rig.dragPitch=rig.cameraMode==='side_wide'?.21:0;rig.camera.zoom=1;rig.zoomOffset={x:0,y:0};rig.updateCameraProjection()};
  el('roam').onchange=()=>{
    canvas.style.touchAction=el('roam').checked?'none':'pan-y';el('roamHelp').hidden=!el('roam').checked;
    if(el('roam').checked)canvas.focus({preventScroll:true});else keys.clear()
  };
  canvas.style.touchAction='pan-y';
  for(const key of ['shirt','pants','skin','cap','shoe']){rig.materials[key].flatShading=true;rig.materials[key].shininess=2;rig.materials[key].needsUpdate=true}
  el('camera').onchange();
  el('replay').onclick=()=>{this.t=0;this.playing=true;this.last=performance.now()};
  el('pause').onclick=()=>{if(this.t>=rig.endTime)this.t=0;this.playing=!this.playing;this.last=performance.now()};
  el('clock').oninput=e=>{this.t=Number(e.target.value);this.playing=false};
  el('truth').onchange=()=>this.setup();

  requestAnimationFrame(t=>this.frame(t));
 }
 set(row){
  this.row=row;this.t=0;this.playing=false;this.video.src=row.input_url;el('predLegend').hidden=!Number.isFinite(row.best_prediction);el('truthLabel').hidden=!row.has_trackman;el('truthLegend').hidden=!row.has_trackman;
  el('truth').checked=row.has_trackman;this.setup()
 }
 setup(){
  if(!this.rig.ready||!this.row)return;
  if(this.motionRow!==this.row){
    this.motionRow=this.row;
    const motion=this.row.club_motion;
    this.motion=motion&&{...motion};
    // Symmetric 25 ms filter keeps the shaft rigid and avoids delaying impact.
    if(motion?.direction)this.motion.direction=motion.direction.map((v,i,keys)=>{
      const prior=keys[Math.max(0,i-1)],next=keys[Math.min(keys.length-1,i+1)];
      const average=v.map((n,j)=>(prior[j]+2*n+next[j])/4),length=Math.hypot(...average);
      return length>.5?average.map(n=>n/length):v;
    });
  }
  this.sceneRow={...this.row,club_motion:this.motion,carry:el('truth').checked?this.row.carry:null};
  el('truthLegend').hidden=!el('truth').checked;this.rig.setupShot(this.sceneRow);el('clock').max=this.rig.endTime;
 }
 frame(now){
  requestAnimationFrame(t=>this.frame(t));const dt=this.last?(now-this.last)/1000:0;this.last=now;this.dt=dt;
  if(!this.sceneRow||!el('range').classList.contains('active'))return;
  if(this.playing)this.t=Math.min(this.rig.endTime,this.t+dt*Number(el('flightRate').value));
  if(this.t>=this.rig.endTime)this.playing=false;
  this.rig.update(this.sceneRow,this.t,0,true);const vt=Math.min(this.t,this.rig.poseDuration);
  if(Number.isFinite(this.video.duration)&&!this.video.seeking&&Math.abs(this.video.currentTime-vt)>.034)this.video.currentTime=vt;
  el('clock').value=this.t;el('time').value=this.t.toFixed(1)+' s';el('pause').textContent=this.playing?'Ⅱ':'▶'
 }
}
