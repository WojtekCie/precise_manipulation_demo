#!/usr/bin/env python3
"""Animation of dc_jack_test's simulated insertion (no robot): one self-contained HTML file, open it in a browser.

  cd pipeline/robot_session
  ./build/dc_jack_test --record build/anim/a.csv [housing mm] [vision off along mm] [across mm] [mu]
  python3 ../tools/dc_jack_anim.py build/anim/dc_jack_anim.html build/anim/a.csv [b.csv ...]
  xdg-open build/anim/dc_jack_anim.html

Side view: the section through the plug's axis (the jack's solid under it, the plug's sleeve and body, tilted).
Top view: the housing, the barrel, the centre pin and the plug face's path. Below: face height and pushing force.
Stdlib only (2026-12-16).
"""
import csv
import json
import sys
from pathlib import Path


def load(path: Path) -> dict:
    meta, result, rows = {}, "", []
    lines = path.read_text().splitlines()
    for line in lines:
        if line.startswith("# result:"):
            result = line[len("# result:"):].strip()
        elif line.startswith("#"):
            for kv in line[1:].split():
                k, _, v = kv.partition("=")
                meta[k] = float(v)
    body = [l for l in lines if not l.startswith("#")]
    reader = csv.reader(body)
    header = next(reader)
    cols = {h: [] for h in header}
    for r in reader:
        for h, v in zip(header, r):
            cols[h].append(float(v))
    return {"name": path.stem, "meta": meta, "result": result, "cols": cols}


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Simulated DC plug insertion</title>
<style>
:root{--bg:#f6f5f2;--panel:#fff;--ink:#1d1d1b;--mute:#6b6a66;--line:#d9d7d1;--metal:#b9bcc2;--housing:#3a3a3d;
--plug:#2f6fd0;--plugbody:#9db8e6;--target:#d0402f;--trail:#2f6fd0;--hole:#ffffff;--accent:#2f6fd0;--force:#d0402f}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--panel:#1f1f1e;--ink:#ecebe7;--mute:#9b9a95;--line:#3a3936;
--metal:#6c7078;--housing:#0b0b0c;--plug:#6ea2f5;--plugbody:#36507c;--target:#f07a6a;--trail:#6ea2f5;--hole:#2a2a29;
--accent:#6ea2f5;--force:#f07a6a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.4 system-ui,sans-serif}
main{max-width:1200px;margin:0 auto;padding:16px}
h1{font-size:18px;margin:0 0 4px}.sub{color:var(--mute);margin:0 0 12px}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:12px}
button,select{font:inherit;padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:var(--panel);color:var(--ink);cursor:pointer}
input[type=range]{flex:1;min-width:200px}
.grid{display:grid;grid-template-columns:3fr 2fr;gap:12px}
@media (max-width:800px){.grid{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px}
.card h2{font-size:13px;font-weight:600;margin:0 0 4px;color:var(--mute)}
canvas{width:100%;display:block}
.read{display:flex;flex-wrap:wrap;gap:16px;margin:12px 0;font-variant-numeric:tabular-nums}
.read b{display:block;font-size:12px;color:var(--mute);font-weight:500}
.phase{font-size:20px;font-weight:600;color:var(--accent)}
.res{color:var(--mute);font-size:13px;margin-top:8px}
</style></head><body><main>
<h1>Simulated DC plug insertion (dc_jack_test)</h1>
<p class="sub">A geometric model of the jack and the tilt-slide controller of <code>peg_search</code>, no robot. Settings as in <code>dc_demo.yaml</code>.</p>
<div class="bar">
<select id="scen"></select>
<button id="play">▶ Start</button>
<select id="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option><option value="8">8×</option></select>
<input id="seek" type="range" min="0" max="1000" value="0">
</div>
<div class="read">
<div><b>phase</b><span class="phase" id="ph">–</span></div>
<div><b>time</b><span id="rt">0</span> s</div>
<div><b>line</b><span id="rl">0</span></div>
<div><b>plug face above the panel</b><span id="rz">0</span> mm</div>
<div><b>tilt</b><span id="rtilt">0</span>°</div>
<div><b>pressing force (command)</b><span id="rf">0</span> N</div>
<div><b>step-overs</b><span id="rs">0</span></div>
</div>
<div class="grid">
<div class="card"><h2>Side view: section through the plug's axis (mm)</h2><canvas id="side" height="420"></canvas></div>
<div class="card"><h2>Top view: path of the plug face (mm)</h2><canvas id="top" height="420"></canvas></div>
</div>
<div class="card" style="margin-top:12px"><h2>Face height (blue, mm) and pressing force (red, N). Click to seek.</h2><canvas id="tl" height="170"></canvas></div>
<div class="res" id="res"></div>
<p class="res">Model simplification: the contact spring sits 4.7 mm deep (CAD). Once the press is released the model pushes the plug back to the spring, while the real jack holds it. What counts is the deepest point before the release. The plotted force is the controller's command (feed-forward), not a measured force.</p>
</main>
<script>
const DATA = __DATA__;
const PH = {10:"move",11:"tilt",12:"descend",13:"press on",14:"settle",15:"preload",
16:"slide (search)",17:"straighten",18:"press in",19:"release",20:"lift",21:"done",22:"tare",
23:"spiral",24:"retry",25:"funnel",26:"plunge",27:"step over"};
const PHC = {16:"#e7b416",27:"#8a5cd0",17:"#2aa36b",18:"#d0402f",24:"#888",20:"#888"};
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
// The jack (dc_jack_test.cpp Jack, about the barrel's axis; mm)
function makeJack(h){return {h,hx0:-4.3,hx1:4.3,hy0:-6.3,hy1:4.3,ox0:-4.6,ox1:4.6,oy0:-6.49,oy1:5.01,gap:2,depth:10.5,pin:1,
 R:[3.396,3.390,3.308,3.268,3.250,3.246],D:[0,0.008,0.054,0.104,0.154,0.2]};}
function solidTop(J,x,y){
 if(x<J.hx0||x>J.hx1||y<J.hy0||y>J.hy1) return (x<J.ox0||x>J.ox1||y<J.oy0||y>J.oy1)?0:-J.gap;
 const r=Math.hypot(x,y);
 if(r>=J.R[0]) return J.h;
 if(r<=J.pin) return J.h-J.pin+Math.sqrt(J.pin*J.pin-r*r);
 if(r<J.R[5]) return J.h-J.depth;
 for(let i=1;i<6;i++) if(r>=J.R[i]){const t=(J.R[i-1]-r)/(J.R[i-1]-J.R[i]);return J.h-(J.D[i-1]+t*(J.D[i]-J.D[i-1]));}
 return J.h;}
let S, J, i=0, playing=false, speed=1, tPlay=0, last=null;
const sel=document.getElementById('scen');
DATA.forEach((d,k)=>{const m=d.meta;const o=document.createElement('option');o.value=k;
 o.textContent=`${d.name}: housing ${m.housing_mm} mm, vision error ${m.off_along_mm}/${m.off_across_mm} mm, μ ${m.mu}, depth ${m.insert_depth_mm} mm, ${m.hold_N} N`;sel.appendChild(o);});
function pick(k){S=DATA[k];J=makeJack(S.meta.housing_mm);i=0;tPlay=0;
 document.getElementById('res').textContent='Result: '+S.result+` · search press ${S.meta.press_N} N, push ${S.meta.hold_N} N, "inserted" depth ${S.meta.insert_depth_mm} mm, contact spring in the model ${S.meta.spring_N} N`;
 draw();}
sel.onchange=()=>pick(+sel.value);
const playBtn=document.getElementById('play');
playBtn.onclick=()=>{playing=!playing;if(playing&&i>=S.cols.t.length-1){i=0;tPlay=0;}playBtn.textContent=playing?'❚❚ Pause':'▶ Start';last=null;};
document.getElementById('speed').onchange=e=>speed=+e.target.value;
const seek=document.getElementById('seek');
seek.oninput=()=>{i=Math.round(seek.value/1000*(S.cols.t.length-1));tPlay=S.cols.t[i];draw();};
function fit(c){const r=c.getBoundingClientRect(),dpr=window.devicePixelRatio||1;const h=+c.getAttribute('height');
 if(c.width!==Math.round(r.width*dpr)){c.width=Math.round(r.width*dpr);c.height=Math.round(h*dpr);c.style.height=h+'px';}
 const g=c.getContext('2d');g.setTransform(dpr,0,0,dpr,0,0);return [g,r.width,h];}
function view(W,H,x0,x1,y0,y1){const k=Math.min(W/(x1-x0),H/(y1-y0));const ox=(W-(x1-x0)*k)/2,oy=(H-(y1-y0)*k)/2;
 return {k,X:x=>ox+(x-x0)*k,Y:y=>H-oy-(y-y0)*k,xa:x0-ox/k,xb:x1+ox/k,ya:y0-oy/k,yb:y1+oy/k};}
function drawSide(){
 const [g,W,H]=fit(document.getElementById('side'));g.clearRect(0,0,W,H);
 const C=S.cols, x=C.x[i], y=C.y[i], z=C.z[i], t=C.tilt[i]*Math.PI/180, m=S.meta;
 const v=view(W,H,-15,9,-10,11);
 g.fillStyle=css('--hole');g.fillRect(0,0,W,H);
 const metal=css('--metal'),hous=css('--housing');const dx=0.04;
 for(let s=v.xa;s<v.xb;s+=dx){const zt=solidTop(J,s,y);const inH=s>=J.hx0&&s<=J.hx1&&y>=J.hy0&&y<=J.hy1;
  g.fillStyle=inH?hous:metal;const yy=v.Y(zt);g.fillRect(v.X(s),yy,dx*v.k+0.6,H-yy);}
 // depths below the panel: the run's "inserted" and the measured full seat
 const mark=(d,txt,dy)=>{g.strokeStyle=css('--target');g.setLineDash([2,4]);g.beginPath();g.moveTo(v.X(5),v.Y(-d));g.lineTo(W,v.Y(-d));g.stroke();
  g.setLineDash([]);g.fillStyle=css('--target');g.font='11px system-ui';g.fillText(txt,v.X(5.2),v.Y(-d)+dy);};
 mark(m.insert_depth_mm,`"inserted" ${m.insert_depth_mm} mm`,-3);mark(8.4,'fully seated 8.4 mm',13);
 // the panel line
 g.strokeStyle=css('--line');g.setLineDash([4,4]);g.beginPath();g.moveTo(0,v.Y(0));g.lineTo(W,v.Y(0));g.stroke();g.setLineDash([]);
 const P=(u,w)=>[v.X(x+u*Math.cos(t)+w*Math.sin(t)),v.Y(z-u*Math.sin(t)+w*Math.cos(t))];
 const poly=(pts,fill)=>{g.beginPath();pts.forEach((p,k)=>{const q=P(...p);k?g.lineTo(...q):g.moveTo(...q);});g.closePath();g.fillStyle=fill;g.fill();};
 const L=m.plug_mm, ro=m.r_out_mm, ri=m.r_in_mm;
 poly([[-4.5,L],[4.5,L],[4.5,L+20],[-4.5,L+20]],css('--plugbody'));
 poly([[ri,0],[ro,0],[ro,L],[ri,L]],css('--plug'));poly([[-ro,0],[-ri,0],[-ri,L],[-ro,L]],css('--plug'));
 // the target (the controller's command for the tip)
 g.strokeStyle=css('--target');g.lineWidth=1.5;const tx=v.X(C.tx[i]),tz=v.Y(C.tz[i]);
 g.beginPath();g.moveTo(tx-5,tz);g.lineTo(tx+5,tz);g.moveTo(tx,tz-5);g.lineTo(tx,tz+5);g.stroke();g.lineWidth=1;
 g.fillStyle=css('--mute');g.font='12px system-ui';
 g.fillText('panel',v.X(-16.5),v.Y(0)+14);g.fillText('jack housing',v.X(4.6),v.Y(J.h)-6);
 g.fillText('+ = controller target',W-130,16);g.fillText('→ slide direction',8,16);
 // scale bar 5 mm
 g.strokeStyle=css('--ink');g.beginPath();g.moveTo(v.X(-14),v.Y(-8.5));g.lineTo(v.X(-9),v.Y(-8.5));g.stroke();g.fillStyle=css('--ink');g.fillText('5 mm',v.X(-13),v.Y(-8.5)-4);}
function drawTop(){
 const [g,W,H]=fit(document.getElementById('top'));g.clearRect(0,0,W,H);
 const C=S.cols, v=view(W,H,-15,9,-8,7);
 const rect=(a,b,c,d,f)=>{g.fillStyle=f;g.fillRect(v.X(a),v.Y(d),(b-a)*v.k,(d-c)*v.k);};
 rect(-15,9,-8,7,css('--metal'));rect(J.ox0,J.ox1,J.oy0,J.oy1,css('--hole'));rect(J.hx0,J.hx1,J.hy0,J.hy1,css('--housing'));
 const circ=(cx,cy,r,f,s)=>{g.beginPath();g.arc(v.X(cx),v.Y(cy),r*v.k,0,2*Math.PI);if(f){g.fillStyle=f;g.fill();}if(s){g.strokeStyle=s;g.stroke();}};
 circ(0,0,3.246,css('--hole'));circ(0,0,1,css('--metal'));
 // the vision's hole estimate (the run's start was aimed at it)
 const ex=-S.meta.off_along_mm, ey=-S.meta.off_across_mm;g.strokeStyle=css('--target');g.setLineDash([3,3]);
 g.beginPath();g.arc(v.X(ex),v.Y(ey),3.246*v.k,0,2*Math.PI);g.stroke();g.setLineDash([]);
 // trail
 g.lineWidth=1.5;for(let k=1;k<=i;k++){g.strokeStyle=PHC[C.phase[k]]||css('--trail');g.beginPath();
  g.moveTo(v.X(C.x[k-1]),v.Y(C.y[k-1]));g.lineTo(v.X(C.x[k]),v.Y(C.y[k]));g.stroke();}g.lineWidth=1;
 g.globalAlpha=0.55;circ(C.x[i],C.y[i],S.meta.r_out_mm,css('--plug'));g.globalAlpha=1;circ(C.x[i],C.y[i],S.meta.r_in_mm,null,css('--ink'));
 g.fillStyle=css('--mute');g.font='12px system-ui';g.fillText('red circle = jack according to vision',8,16);
 g.fillText('path: yellow search, purple step-over, green straighten, red press in',8,H-8);}
function drawTL(){
 const [g,W,H]=fit(document.getElementById('tl'));g.clearRect(0,0,W,H);
 const C=S.cols,n=C.t.length,T=C.t[n-1];const X=t=>30+(W-60)*t/T;
 for(let k=1;k<n;k++){const c=PHC[C.phase[k]];if(c){g.fillStyle=c;g.globalAlpha=0.25;g.fillRect(X(C.t[k-1]),0,X(C.t[k])-X(C.t[k-1])+0.5,H);}}g.globalAlpha=1;
 const Yz=z=>H-10-(z+9)/(13)*(H-20), Yf=f=>H-10-f/18*(H-20);
 g.strokeStyle=css('--line');g.beginPath();g.moveTo(30,Yz(0));g.lineTo(W-30,Yz(0));g.stroke();
 const plot=(arr,Y,c)=>{g.strokeStyle=c;g.lineWidth=1.5;g.beginPath();for(let k=0;k<n;k++){const p=[X(C.t[k]),Y(arr[k])];k?g.lineTo(...p):g.moveTo(...p);}g.stroke();g.lineWidth=1;};
 g.save();g.beginPath();g.rect(0,0,W,H);g.clip();plot(C.z,Yz,css('--plug'));plot(C.force.map(f=>Math.max(0,f)),Yf,css('--force'));g.restore();
 g.fillStyle=css('--mute');g.font='11px system-ui';g.fillText('0 mm',2,Yz(0)+4);g.fillText('-4,5',2,Yz(-4.5)+4);g.fillText('-8,4',2,Yz(-8.4)+4);g.fillText(S.meta.hold_N+' N',W-28,Yf(S.meta.hold_N)+4);g.fillText(S.meta.press_N+' N',W-28,Yf(S.meta.press_N)+4);
 g.strokeStyle=css('--ink');g.beginPath();g.moveTo(X(C.t[i]),0);g.lineTo(X(C.t[i]),H);g.stroke();
 document.getElementById('tl').onclick=e=>{const r=e.target.getBoundingClientRect();const t=Math.max(0,Math.min(T,(e.clientX-r.left-30)/(r.width-60)*T));
  i=C.t.findIndex(v=>v>=t);if(i<0)i=n-1;tPlay=C.t[i];draw();};}
function draw(){const C=S.cols;
 document.getElementById('ph').textContent=PH[C.phase[i]]||C.phase[i];document.getElementById('rt').textContent=C.t[i].toFixed(1);
 document.getElementById('rl').textContent=C.line[i]+1;document.getElementById('rz').textContent=C.z[i].toFixed(2);
 document.getElementById('rtilt').textContent=C.tilt[i].toFixed(1);document.getElementById('rf').textContent=C.force[i].toFixed(1);
 document.getElementById('rs').textContent=C.steps[i];seek.value=Math.round(i/(C.t.length-1)*1000);
 drawSide();drawTop();drawTL();}
function loop(ts){if(playing){if(last!==null){tPlay+=(ts-last)/1000*speed;const C=S.cols;while(i<C.t.length-1&&C.t[i+1]<=tPlay)i++;
  if(i>=C.t.length-1){playing=false;playBtn.textContent='▶ Start';}draw();}last=ts;}requestAnimationFrame(loop);}
window.addEventListener('resize',draw);
matchMedia('(prefers-color-scheme: dark)').addEventListener('change',draw);
{const q=new URLSearchParams(location.hash.slice(1));const k=Math.min(DATA.length-1,+(q.get('s')||0));sel.value=k;pick(k);
 if(q.get('t')){const C=S.cols;i=C.t.findIndex(v=>v>=+q.get('t'));if(i<0)i=C.t.length-1;tPlay=C.t[i];draw();}}
requestAnimationFrame(loop);
</script></body></html>
"""


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    out = Path(sys.argv[1])
    data = [load(Path(p)) for p in sys.argv[2:]]
    out.write_text(PAGE.replace("__DATA__", json.dumps(data, separators=(",", ":"))))
    print(f"{out}: {len(data)} run(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
