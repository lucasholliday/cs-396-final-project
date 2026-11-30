// Compare the projected shoe separation against manually identified ankle pairs.
const fs=require('fs'),path=require('path'),vm=require('vm');
const root=path.resolve(__dirname,'..');
const T=global.THREE=require(path.join(root,'vendor/three/three.min.js'));
global.window={THREE:T,devicePixelRatio:1};
T.WebGLRenderer=class {constructor(){this.shadowMap={}}setPixelRatio(){}setSize(){}render(scene,camera){scene.updateMatrixWorld(true);camera.updateMatrixWorld(true)}};
const read=file=>fs.readFileSync(path.join(root,file),'utf8');
vm.runInThisContext(read('scripts/range_scene.js'));
const data=JSON.parse(read('outputs/research_viewer/index.html').match(/const data=(.*?);const \$/)[1]);
if(process.argv[3]){
  const reference=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
  for(const row of data) if(reference[row.id])row.avatar_motion.frames=reference[row.id];
}
const rig=new window.SwingRange({clientWidth:720,clientHeight:600,style:{},addEventListener(){}});
const out='experiments/pose_identity_v1/';
let entries=['shot,frame,finish,identified,dx,dy,dz'];
let first=new Set();
for(const line of read(out+'ankle_review.csv').trim().split('\n').slice(1)){
  const [shot,...values]=line.split(',');
  const [frame,lx,ly,rx,ry]=values.map(Number);
  const row=data.find(r=>r.id===shot);
  rig.update(row,frame/row.fps,25);
  const pair=rig.shoes[0].position.clone().sub(rig.shoes[1].position);
  const correct=pair.x*(lx-rx)-pair.y*(ly-ry)>0;
  entries.push([shot,frame,Number(first.has(shot)),Number(correct),pair.x,-pair.y,-pair.z].join(','));
  first.add(shot);
}
fs.writeFileSync(path.join(root,out,'shoe_'+(process.argv[2]||'current')+'.csv'),entries.join('\n')+'\n');
