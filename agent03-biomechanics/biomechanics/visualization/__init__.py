"""Self-contained orthographic 3-D track viewer with drag rotation and time slider."""
import json
from pathlib import Path

import numpy as np


def write_viewer(track, bones, output: Path):
    frames = np.stack(tuple(track.markers_m.values()), axis=1)
    labels = list(track.markers_m)
    edges = [[labels.index(a), labels.index(b)] for a, b in bones]
    payload = json.dumps({"frames": np.where(np.isfinite(frames), frames, None).tolist(), "edges": edges},
                         allow_nan=False)
    html = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>HME 三维骨架</title>
<style>body{background:#101925;color:#fff;font:16px system-ui;max-width:820px;margin:2em auto}
canvas{width:100%;background:#1a2a3b;touch-action:none}input{width:100%}</style>
<h1>三维骨架</h1><p>拖动旋转视角，使用滑块逐帧查看。</p>
<canvas width="820" height="500" aria-label="3D skeleton"></canvas>
<label>帧 <output></output><input type="range" min="0" value="0"></label>
<script>
const data = PAYLOAD;
const canvas = document.querySelector('canvas'), ctx = canvas.getContext('2d');
const slider = document.querySelector('input'); slider.max = data.frames.length - 1;
let yaw = .6, pitch = .2;
const points = data.frames.flat().filter(p => p.every(v => v !== null));
const first = points[0] || [0,0,0];
const lo = [...first], hi = [...first];
for (const point of points) point.forEach((v,i) => { lo[i]=Math.min(lo[i],v); hi[i]=Math.max(hi[i],v); });
const center = lo.map((v,i)=>(v+hi[i])/2);
const scale = 340 / Math.max(Math.hypot(...hi.map((v,i)=>v-lo[i])), .001);
function draw(){
  ctx.clearRect(0,0,820,500);
  const frame = +slider.value; document.querySelector('output').textContent = frame+1;
  const p = data.frames[frame].map(point=>{
    if (point.some(v=>v===null)) return null;
    const [x,y,z] = point.map((v,i)=>v-center[i]);
    const depth = x*Math.sin(yaw)+y*Math.cos(yaw);
    return [410+scale*(x*Math.cos(yaw)-y*Math.sin(yaw)), 250-scale*(z*Math.cos(pitch)-depth*Math.sin(pitch))];
  });
  ctx.strokeStyle='#6fe3d9'; ctx.lineWidth=4;
  for(const [a,b] of data.edges){
    if (!p[a] || !p[b]) continue;
    ctx.beginPath();ctx.moveTo(...p[a]);ctx.lineTo(...p[b]);ctx.stroke();
  }
  ctx.fillStyle='#ffdc83';
  for(const q of p){if(q){ctx.beginPath();ctx.arc(...q,5,0,2*Math.PI);ctx.fill();}}
}
canvas.onpointerdown=e=>canvas.setPointerCapture(e.pointerId);
canvas.onpointermove=e=>{if(canvas.hasPointerCapture(e.pointerId)){yaw+=e.movementX*.01;pitch+=e.movementY*.01;draw();}};
slider.oninput=draw;draw();
</script></html>"""
    output.write_text(html.replace("PAYLOAD", payload), encoding="utf-8")
