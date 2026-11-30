// Sample the actual range animation at native review timestamps, including setup/impact overrides.
const fs = require('fs'), path = require('path'), vm = require('vm');
const root = path.resolve(__dirname, '..');
const T = global.THREE = require(path.join(root,'vendor/three/three.min.js'));
global.window = {THREE:T, devicePixelRatio:1};
T.WebGLRenderer = class {
  constructor() { this.shadowMap = {}; }
  setPixelRatio() {} setSize() {}
  render(scene,camera) { scene.updateMatrixWorld(true); camera.updateMatrixWorld(true); }
};
const read = file => fs.readFileSync(path.join(root,file),'utf8');
vm.runInThisContext(read('scripts/range_scene.js'));
const rows = JSON.parse(read('outputs/research_viewer/index.html').match(/const data=(.*?);const \$/)[1]);
const out = 'experiments/pose_identity_v1';
const priors = JSON.parse(read(out+'/prior_club_motion.json'));
const samples = ['shot,method,source_frame,estimate'];
for (const row of rows.filter(r=>Object.hasOwn(priors,r.id))) {
  const trace = JSON.parse(read('data/processed/native_swing_shaft/'+row.id+'.json'));
  for (const [method,motion] of [['rendered current',row.club_motion],['rendered previous',priors[row.id]]]) {
    const rig = new window.SwingRange({clientWidth:720,clientHeight:600,style:{},addEventListener(){}});
    const shot = {...row,club_motion:motion};
    [...trace.times,...row.world.map((_,i)=>i/row.fps)].forEach((time,i)=>{
      rig.update(shot,time,25);
      const grip = rig.hands[0].position.clone().lerp(rig.hands[1].position,.5);
      const delta = rig.clubhead.position.clone().sub(grip);
      samples.push([row.id,method,i<trace.times.length?i:'pose_'+(i-trace.times.length),Math.atan2(-delta.y,delta.x)*180/Math.PI].join(','));
    });
  }
}
fs.writeFileSync(path.join(root,out,'rendered_club.csv'),samples.join('\n')+'\n');
