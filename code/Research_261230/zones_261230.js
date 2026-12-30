'use strict';
const Zones = (() => {
  const geo = typeof module === 'undefined' ? Geo : require('../System1228/geometry_261228.js');
  const demo = {height:4, fov:70, roll:0, err:2, speed:6, heading:0, buffer:15, gap:15, red:8, yellow:20};
  const names = ['常规','警戒','危险'];
  function assess(p,w,h,c,dy=2,dh=1){
    const fail = (reason, tests=[])=>({state:'无法可靠定位',reason,tests});
    if (!c || !['height','fov','roll','speed','buffer','gap','red','yellow','horizon'].every(k=>Number.isFinite(c[k])) ||
        !(c.height>0 && c.fov>0 && c.fov<180 && Math.abs(c.roll)<90 && c.speed>=0 && c.buffer>=0 && c.gap>=0 && c.red>=0 && c.red<c.yellow && c.horizon>0 && c.horizon<100))
      return fail('缺少标定或参数无效');
    const tests=[];
    for (const dv of new Set([0,-dy,dy])) for (const dz of new Set([0,-dh,dh])){
      const cc={...c,horizon:c.horizon+dz}, v=p.v+dv;
      const r=(v>=0 && v<h && p.u>=0 && p.u<w && cc.horizon>0 && cc.horizon<100) ? geo.ray(p.u,v,w,h,cc):null;
      tests.push({dv,dz,d:r && Number.isFinite(r.d) && r.d<=10000 ? r.d:null,
                  zone:r && Number.isFinite(r.d) && r.d<=10000 ? names[geo.assess(r,c,null).cur]:null});
    }
    if (tests.some(t=>t.d===null))return fail('投影越界、超出量程或射线不与前方水面相交',tests);
    const zones=[...new Set(tests.map(t=>t.zone))];
    return {state:zones.length===1?'分区稳定':'可能跨区',zone:tests[0].zone,zones,
            lo:Math.min(...tests.map(t=>t.d)),hi:Math.max(...tests.map(t=>t.d)),tests};
  }
  function analyze(mask,w,h,c,example=false){
    const {points,horizon,overflow}=geo.extract(mask,w,h);
    const config=example?{...demo,horizon:c?.horizon??horizon}:c;
    let b=0,t=0;
    const data=points.map(p=>{
      const {u,v,area,box,boundary}=p;
      return {id:boundary?'B'+(++b):'T'+(++t),u,v,area,box,
        direct:assess(p,w,h,config,0,0),point:assess(p,w,h,config,2,0),
        horizon:assess(p,w,h,config,0,1),joint:assess(p,w,h,config)};
    });
    return {config,example,overflow,data};
  }
  return {assess,analyze,demo};
})();
if(typeof module!=='undefined')module.exports=Zones;
if(typeof require!=='undefined' && require.main===module){
  const fs=require('fs');
  function next(n){
    const buf=Buffer.alloc(n);
    for(let j=0;j<n;){
      let k=fs.readSync(0,buf,j,n-j,null);
      if(!k)return null;
      j+=k;
    }
    return buf;
  }
  for(let header;(header=next(12));){
    const w=header.readUInt32LE(0),h=header.readUInt32LE(4),hz=header.readUInt32LE(8);
    const mask=next(w*h);
    if(!mask)throw Error('partial mask');
    const result=Zones.analyze(mask,w,h,{horizon:hz||undefined},true);
    fs.writeSync(1,JSON.stringify(result)+'\n');
  }
}
