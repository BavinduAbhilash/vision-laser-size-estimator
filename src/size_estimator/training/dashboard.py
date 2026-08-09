# ruff: noqa: E501, RUF001
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import subprocess
import time
from collections.abc import Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import Any
from urllib.parse import unquote, urlparse

MASK_MAP50 = "metrics/mAP50(M)"
MASK_MAP5095 = "metrics/mAP50-95(M)"
MASK_PRECISION = "metrics/precision(M)"
MASK_RECALL = "metrics/recall(M)"
BOX_MAP5095 = "metrics/mAP50-95(B)"
RUN_IMAGE_PATTERNS = (
    "train_batch*.jpg",
    "val_batch*.jpg",
    "labels.jpg",
    "results.png",
    "confusion_matrix*.png",
)


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Vision Model Training</title>
  <style>
    :root{color-scheme:dark;--bg:#07101f;--panel:#101d31;--line:#223654;--muted:#90a5c2;
      --text:#edf5ff;--cyan:#35d8ff;--green:#66e3a4;--amber:#ffc766;--pink:#ff76a9}
    *{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 80% -20%,#17355a 0,
      transparent 38%),var(--bg);color:var(--text);font:15px Inter,Segoe UI,system-ui,sans-serif}
    main{max-width:1180px;margin:auto;padding:28px 22px 42px}.top{display:flex;justify-content:space-between;
      gap:18px;align-items:center;margin-bottom:22px}.eyebrow{color:var(--cyan);font-size:12px;font-weight:700;
      letter-spacing:.16em;text-transform:uppercase}h1{font-size:clamp(25px,4vw,40px);margin:5px 0 4px}
    .sub,.label,.foot{color:var(--muted)}.status{display:flex;align-items:center;gap:9px;background:#13243b;
      border:1px solid var(--line);border-radius:999px;padding:9px 14px;font-weight:650}.dot{width:9px;height:9px;
      background:var(--green);border-radius:50%;box-shadow:0 0 0 5px #66e3a422;animation:pulse 1.7s infinite}
    .status.stale .dot{background:var(--amber);box-shadow:none;animation:none}.status.complete .dot{background:var(--cyan)}
    @keyframes pulse{50%{opacity:.42}}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
    .card,.panel{background:linear-gradient(145deg,#12223aee,#0d1829ee);border:1px solid var(--line);
      border-radius:16px;box-shadow:0 16px 45px #0004}.card{padding:17px}.value{font-size:26px;font-weight:760;
      margin-top:7px;letter-spacing:-.03em}.value small{font-size:13px;color:var(--muted);font-weight:500}
    .progress{height:8px;margin:22px 0 8px;background:#06101e;border-radius:99px;overflow:hidden}
    .progress i{display:block;width:0;height:100%;background:linear-gradient(90deg,var(--cyan),var(--green));
      border-radius:99px;transition:width .5s}.progress-meta{display:flex;justify-content:space-between;color:var(--muted);
      font-size:13px}.panels{display:grid;grid-template-columns:2fr 1fr;gap:14px;margin-top:14px}.panel{padding:18px}
    .panel h2{font-size:15px;margin:0 0 14px}canvas{width:100%;height:280px;display:block}.gpu-row{margin:15px 0}
    .gpu-row>div:first-child{display:flex;justify-content:space-between;margin-bottom:7px}.meter{height:8px;background:#07111f;
      border-radius:99px;overflow:hidden}.meter i{display:block;height:100%;background:var(--cyan);border-radius:99px}
    .gpu-name{font-size:18px;font-weight:700;margin:5px 0 20px}.best{border-top:1px solid var(--line);margin-top:20px;
      padding-top:16px;display:grid;grid-template-columns:1fr 1fr;gap:12px}.best b{font-size:19px;display:block;margin-top:4px}
    .foot{font-size:12px;margin-top:16px;display:flex;justify-content:space-between;gap:20px;word-break:break-all}
    .distance-panels{display:grid;grid-template-columns:1.15fr 1fr;gap:14px;margin-top:14px}
    .preview{width:100%;max-height:430px;object-fit:contain;background:#050b14;border:1px solid var(--line);border-radius:11px}
    .sample-canvas{width:100%;height:auto;max-height:430px;object-fit:contain;background:#050b14;border:1px solid var(--line);border-radius:11px}
    .controls{display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:end}.controls .wide{grid-column:1/-1}
    input[type=range]{width:100%;accent-color:var(--cyan)}input[type=number]{width:100%;margin-top:6px;padding:9px 10px;
      border-radius:8px;border:1px solid var(--line);background:#07111f;color:var(--text)}.projection-readout{display:grid;
      grid-template-columns:1fr 1fr;gap:10px;margin:14px 0}.projection-readout div{background:#091526;border-radius:10px;padding:11px}
    .projection-readout b{font-size:19px;display:block;margin-top:4px}.formula{font:13px ui-monospace,SFMono-Regular,Consolas,monospace;
      color:var(--cyan);background:#07111f;padding:10px;border-radius:9px;margin-top:12px}.science{margin-top:14px;border-left:3px solid var(--green)}
    .science strong{color:var(--green)}.science p{color:var(--muted);line-height:1.55;margin:8px 0 0}
    .gallery{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.artifact{background:#091526;border:1px solid var(--line);
      border-radius:11px;overflow:hidden}.artifact img{width:100%;aspect-ratio:16/10;object-fit:contain;background:#030810;display:block}
    .artifact-info{padding:10px}.artifact-info b{display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
    .artifact-info span{color:var(--muted);font-size:11px;display:block;margin-top:4px}.gallery-head{display:flex;
      justify-content:space-between;align-items:center;gap:15px;margin-bottom:14px}.live-note{font-size:12px;color:var(--green)}
    .error{color:#ff9aac;margin-top:10px}@media(max-width:800px){.grid{grid-template-columns:1fr 1fr}.panels{grid-template-columns:1fr}}
    @media(max-width:800px){.distance-panels{grid-template-columns:1fr}.gallery{grid-template-columns:1fr 1fr}}
    @media(max-width:480px){.grid,.gallery{grid-template-columns:1fr}.top{align-items:flex-start;flex-direction:column}.controls{grid-template-columns:1fr}}
  </style>
</head>
<body><main>
  <div class="top"><div><div class="eyebrow">Distance-aware segmentation</div><h1>Live training</h1>
    <div class="sub">Generic-object mask model · auto-refreshes every 5 seconds</div></div>
    <div id="status" class="status"><span class="dot"></span><span>Connecting…</span></div></div>
  <section class="grid">
    <div class="card"><div class="label">Epoch</div><div id="epoch" class="value">—</div></div>
    <div class="card"><div class="label">Mask mAP50</div><div id="map50" class="value">—</div></div>
    <div class="card"><div class="label">Mask mAP50–95</div><div id="map95" class="value">—</div></div>
    <div class="card"><div class="label">Estimated time left</div><div id="eta" class="value">—</div></div>
  </section>
  <div class="progress"><i id="progress"></i></div><div class="progress-meta"><span id="elapsed">Waiting for metrics</span><span id="percent">0%</span></div>
  <section class="panels">
    <div class="panel"><h2>Validation mask quality</h2><canvas id="chart"></canvas></div>
    <div class="panel"><h2>GPU</h2><div id="gpu"><div class="sub">Reading NVIDIA telemetry…</div></div>
      <div class="best"><div><span class="label">Best epoch</span><b id="bestEpoch">—</b></div>
        <div><span class="label">Best mAP50–95</span><b id="bestMap">—</b></div></div></div>
  </section>
  <section class="panel" style="margin-top:14px"><div class="gallery-head"><h2 style="margin:0">Live training visuals</h2>
    <span class="live-note">Checks for new train/validation artifacts every 5 seconds</span></div>
    <div id="trainingGallery" class="gallery"><div class="sub">Waiting for trainer images…</div></div></section>
  <section class="distance-panels">
    <div class="panel"><h2>Live training image: main object + external-distance cells</h2>
      <canvas id="sampleCanvas" class="sample-canvas"></canvas>
      <div id="sampleMeta" class="sub" style="margin-top:10px">Loading a training image and polygon…</div></div>
    <div class="panel"><h2>Distance vs projected square size</h2>
      <div class="controls"><label class="wide"><span class="label">Injected distance: <b id="distanceLabel">0.75 m</b></span>
        <input id="distanceSlider" type="range" min="0.01" max="10" step="0.01" value="0.75"></label>
        <label><span class="label">Calibrated focal length (px)</span><input id="focalInput" type="number" min="1" value="1000"></label>
        <label><span class="label">Physical cell side (mm)</span><input id="cellInput" type="number" min="0.1" step="0.1" value="12"></label></div>
      <div class="projection-readout"><div><span class="label">Ideal projected side</span><b id="idealCell">—</b></div>
        <div><span class="label">Practical rendered side</span><b id="renderedCell">—</b></div></div>
      <canvas id="projectionChart" style="height:230px"></canvas>
      <div class="formula">cell_px = focal_length_px × cell_mm ÷ (distance_m × 1000)</div></div>
  </section>
  <section class="panel" style="margin-top:14px"><div class="gallery-head"><h2 style="margin:0">OUR MODEL prediction</h2>
    <span class="live-note">Refreshes when a new best checkpoint is saved</span></div>
    <img id="modelPreview" class="preview" alt="Prediction made by this project's current best model">
    <div id="modelMeta" class="sub" style="margin-top:10px">Waiting for the first best-checkpoint inference…</div></section>
  <div class="panel science"><strong>Scientific basis and practical limit</strong>
    <p>This inverse curve is the calibrated pinhole-camera projection law. The renderer rounds to whole pixels and clamps
      cells to 3–96 px for visibility. It is physically meaningful for the calibrated lens when the external distance represents
      the segmented surface. Tilt, lens distortion, depth variation, or a distance measured on another surface require pose/depth
      correction; an arbitrary photo plus a guessed distance is a visualization, not a traceable measurement.</p></div>
  <div id="error" class="error"></div><div class="foot"><span id="runPath"></span><span id="updated"></span></div>
</main>
<script>
const $=id=>document.getElementById(id), pct=v=>Number.isFinite(v)?(v*100).toFixed(1)+'%':'—';
function duration(s){if(!Number.isFinite(s))return '—';if(s<60)return Math.round(s)+' sec';
  const h=Math.floor(s/3600),m=Math.round((s%3600)/60);return h?h+'h '+m+'m':m+' min'}
function draw(rows){const c=$('chart'),dpr=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;c.width=w*dpr;c.height=h*dpr;
  const x=c.getContext('2d');x.scale(dpr,dpr);x.clearRect(0,0,w,h);const p={l:42,r:14,t:12,b:31},cw=w-p.l-p.r,ch=h-p.t-p.b;
  x.strokeStyle='#223654';x.fillStyle='#90a5c2';x.font='11px Segoe UI';for(let i=0;i<=4;i++){const y=p.t+ch*i/4;
    x.beginPath();x.moveTo(p.l,y);x.lineTo(w-p.r,y);x.stroke();x.fillText(((1-i/4)*100).toFixed(0)+'%',4,y+4)}
  const series=[['mask_map50','#35d8ff'],['mask_map50_95','#66e3a4'],['mask_precision','#ff76a9'],['mask_recall','#ffc766']];
  series.forEach(([key,color])=>{x.strokeStyle=color;x.lineWidth=2;x.beginPath();rows.forEach((r,i)=>{const xx=p.l+(rows.length===1?cw/2:i*cw/(rows.length-1));
    const yy=p.t+ch*(1-Math.max(0,Math.min(1,r[key]||0)));i?x.lineTo(xx,yy):x.moveTo(xx,yy)});x.stroke()});
  x.fillStyle='#90a5c2';if(rows.length){x.fillText('1',p.l,h-8);x.fillText(String(rows.at(-1).epoch),w-p.r-15,h-8)}
  let lx=p.l;[['mAP50','#35d8ff'],['mAP50–95','#66e3a4'],['precision','#ff76a9'],['recall','#ffc766']].forEach(([n,col])=>{
    x.fillStyle=col;x.fillRect(lx,1,8,8);x.fillStyle='#90a5c2';x.fillText(n,lx+12,9);lx+=n.length*6.3+29})}
function meter(name,value,suffix='%',max=100){return `<div class="gpu-row"><div><span>${name}</span><b>${value}${suffix}</b></div><div class="meter"><i style="width:${Math.min(100,value/max*100)}%"></i></div></div>`}
let galleryKey='';function renderRunImages(items,epoch){const key=epoch+JSON.stringify(items.map(i=>[i.name,i.modified_ns]));if(key===galleryKey)return;galleryKey=key;
  $('trainingGallery').innerHTML=items.length?items.map((item,n)=>`<article class="artifact"><img id="artifact${n}" src="${item.url}" alt="${item.kind}"
    onload="document.getElementById('detail${n}').textContent+=' · '+this.naturalWidth+'×'+this.naturalHeight+' px'"><div class="artifact-info"><b title="${item.name}">${item.name}</b>
    <span>${item.kind} · available at epoch ${epoch}</span><span id="detail${n}">${item.size_kb.toFixed(0)} KB · saved ${new Date(item.modified_ms).toLocaleTimeString()}</span></div></article>`).join(''):
    '<div class="sub">Trainer has not written visual artifacts yet.</div>'}
let modelPreviewKey='';function renderModelPreview(preview,best){if(!preview)return;const key=String(preview.modified_ns);if(key!==modelPreviewKey){
  modelPreviewKey=key;$('modelPreview').src='/preview.png?v='+key}const detail=preview.is_valid?`valid mask · median cell ${preview.cell_width_px}×${preview.cell_height_px}px · ${preview.cell_count} mask-overlapping cells`:
  `NO OBJECT DETECTED · ${(preview.warnings||[]).join('; ')}`;$('modelMeta').textContent=`Actual inference from OUR MODEL · best epoch ${best?.epoch||'—'} · confidence ${(preview.confidence*100).toFixed(1)}% · external distance ${(preview.distance_mm/1000).toFixed(2)} m · estimated ${preview.estimated_width_mm.toFixed(1)}×${preview.estimated_height_mm.toFixed(1)} mm · ${preview.mask_pixel_count.toLocaleString()} mask pixels · ${detail}`}
let currentSample=null,currentSampleImage=null,sampleCursor=0,sampleLoading=false;
function drawSample(){if(!currentSample||!currentSampleImage)return;const c=$('sampleCanvas'),im=currentSampleImage,w=im.naturalWidth,h=im.naturalHeight;
  c.width=w;c.height=h;const x=c.getContext('2d');x.drawImage(im,0,0,w,h);const points=currentSample.main_polygon.map(([px,py])=>[px*w,py*h]);
  const path=new Path2D();points.forEach(([px,py],i)=>i?path.lineTo(px,py):path.moveTo(px,py));path.closePath();x.fillStyle='#35d8ff33';x.fill(path);
  x.strokeStyle='#35d8ff';x.lineWidth=Math.max(2,w/500);x.stroke(path);const meters=+$('distanceSlider').value,d=meters*1000,
  baseF=+$('focalInput').value,L=+$('cellInput').value,fx=baseF*w/1280,fy=baseF*h/720,cellW=Math.max(3,Math.min(96,Math.round(fx*L/d))),
  cellH=Math.max(3,Math.min(96,Math.round(fy*L/d))),xs=points.map(p=>p[0]),ys=points.map(p=>p[1]),minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);
  x.save();x.clip(path);x.strokeStyle='#66e3a4';x.lineWidth=Math.max(1,w/900);for(let gx=Math.floor(minX/cellW)*cellW;gx<=maxX;gx+=cellW){x.beginPath();x.moveTo(gx,minY);x.lineTo(gx,maxY);x.stroke()}
  for(let gy=Math.floor(minY/cellH)*cellH;gy<=maxY;gy+=cellH){x.beginPath();x.moveTo(minX,gy);x.lineTo(maxX,gy);x.stroke()}x.restore();
  const widthMm=(maxX-minX)*d/fx,heightMm=(maxY-minY)*d/fy;x.fillStyle='#06101ddd';x.fillRect(0,0,w,Math.max(38,h*.065));x.fillStyle='#edf5ff';
  x.font=`${Math.max(15,w/45)}px Segoe UI`;x.fillText(`${meters.toFixed(2)} m · ${cellW}×${cellH}px cells · size ${Math.round(widthMm)}×${Math.round(heightMm)}mm`,12,Math.max(26,h*.043));
  $('sampleMeta').textContent=`${currentSample.name} · ${w}×${h}px · ${currentSample.instances} annotated object(s) · main mask ${(currentSample.main_mask_fraction*100).toFixed(1)}% of frame · illustrative public-photo projection`}
async function loadDatasetSample(count){if(sampleLoading||!count)return;sampleLoading=true;try{const index=sampleCursor%count;sampleCursor+=37;
  const response=await fetch('/api/dataset-sample/'+index,{cache:'no-store'});if(!response.ok)throw Error('sample unavailable');const sample=await response.json(),im=new Image();
  im.onload=()=>{currentSample=sample;currentSampleImage=im;drawSample();sampleLoading=false};im.onerror=()=>{sampleLoading=false};im.src=sample.image_url}catch(e){sampleLoading=false}}
function drawProjection(){const meters=+$('distanceSlider').value,d=meters*1000,f=+$('focalInput').value,L=+$('cellInput').value,minD=10,maxD=10000;
  $('distanceLabel').textContent=meters.toFixed(2)+' m';const ideal=f*L/d,rendered=Math.max(3,Math.min(96,Math.round(ideal)));
  $('idealCell').textContent=ideal.toFixed(1)+' px';$('renderedCell').textContent=rendered+' px';const c=$('projectionChart'),
  ratio=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;c.width=w*ratio;c.height=h*ratio;const x=c.getContext('2d');x.scale(ratio,ratio);
  const p={l:43,r:12,t:13,b:31},cw=w-p.l-p.r,ch=h-p.t-p.b,maxY=Math.max(100,f*L/minD);x.clearRect(0,0,w,h);x.font='11px Segoe UI';
  for(let i=0;i<=4;i++){const yy=p.t+ch*i/4;x.strokeStyle='#223654';x.beginPath();x.moveTo(p.l,yy);x.lineTo(w-p.r,yy);x.stroke();
    x.fillStyle='#90a5c2';x.fillText(Math.round(maxY*(1-i/4))+'px',2,yy+4)}let first=true;x.strokeStyle='#35d8ff';x.lineWidth=2;x.beginPath();
  const xFor=z=>p.l+Math.log(z/minD)/Math.log(maxD/minD)*cw;for(let z=minD;z<=maxD;z+=20){const xx=xFor(z),yy=p.t+ch*(1-Math.min(1,(f*L/z)/maxY));first?(x.moveTo(xx,yy),first=false):x.lineTo(xx,yy)}x.stroke();
  const markerX=xFor(d),markerY=p.t+ch*(1-Math.min(1,ideal/maxY));x.strokeStyle='#66e3a4';x.setLineDash([4,4]);
  x.beginPath();x.moveTo(markerX,p.t);x.lineTo(markerX,p.t+ch);x.stroke();x.setLineDash([]);x.fillStyle='#66e3a4';x.beginPath();x.arc(markerX,markerY,5,0,Math.PI*2);x.fill();
  x.fillStyle='#90a5c2';[[10,'0.01'],[100,'0.1'],[1000,'1'],[10000,'10']].forEach(([z,label])=>x.fillText(label+' m',xFor(z)-8,h-8));drawSample()}
async function refresh(){try{const r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error('Status request failed');const d=await r.json(),v=d.latest||{};
  const s=$('status');s.className='status '+d.state;s.querySelector('span:last-child').textContent=d.state_label;
  $('epoch').innerHTML=`${d.current_epoch} <small>/ ${d.total_epochs}</small>`;$('map50').textContent=pct(v.mask_map50);
  $('map95').textContent=pct(v.mask_map50_95);$('eta').textContent=duration(d.eta_seconds);$('progress').style.width=d.progress_percent+'%';
  $('percent').textContent=d.progress_percent.toFixed(1)+'%';$('elapsed').textContent=duration(d.elapsed_seconds)+' elapsed · '+duration(d.epoch_seconds)+' / epoch';
  $('bestEpoch').textContent=d.best?.epoch||'—';$('bestMap').textContent=pct(d.best?.mask_map50_95);$('runPath').textContent=d.run_directory;
  $('updated').textContent='Updated '+new Date().toLocaleTimeString();draw(d.history||[]);const g=d.gpu;
  $('gpu').innerHTML=g?`<div class="gpu-name">${g.name}</div>${meter('Utilization',g.utilization)}${meter('VRAM',g.memory_used,' / '+g.memory_total+' MiB',g.memory_total)}${meter('Temperature',g.temperature,'°C',100)}`:'<div class="sub">GPU telemetry unavailable</div>';
  renderRunImages(d.run_images||[],d.current_epoch);renderModelPreview(d.preview,d.best);loadDatasetSample(d.dataset_sample_count||0);
  $('error').textContent=''}catch(e){$('error').textContent='Dashboard update failed: '+e.message;$('status').className='status stale';
  $('status').querySelector('span:last-child').textContent='Disconnected'}}['distanceSlider','focalInput','cellInput'].forEach(id=>$(id).addEventListener('input',drawProjection));
  refresh();drawProjection();setInterval(refresh,5000);addEventListener('resize',()=>{drawProjection();refresh()});
</script></body></html>"""


def _finite_float(value: str | None) -> float | None:
    try:
        number = float(value) if value is not None else math.nan
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def read_training_results(results_path: Path) -> list[dict[str, float | int | None]]:
    if not results_path.is_file():
        return []
    rows: list[dict[str, float | int | None]] = []
    with results_path.open(encoding="utf-8-sig", newline="") as stream:
        for raw in csv.DictReader(stream):
            epoch = _finite_float(raw.get("epoch"))
            if epoch is None:
                continue
            mask_map50_95 = _finite_float(raw.get(MASK_MAP5095))
            box_map50_95 = _finite_float(raw.get(BOX_MAP5095))
            rows.append(
                {
                    "epoch": int(epoch),
                    "elapsed_seconds": _finite_float(raw.get("time")),
                    "mask_map50": _finite_float(raw.get(MASK_MAP50)),
                    "mask_map50_95": mask_map50_95,
                    "box_map50_95": box_map50_95,
                    "fitness": (mask_map50_95 or 0.0) + (box_map50_95 or 0.0),
                    "mask_precision": _finite_float(raw.get(MASK_PRECISION)),
                    "mask_recall": _finite_float(raw.get(MASK_RECALL)),
                }
            )
    return rows


def read_gpu_status() -> dict[str, float | int | str] | None:
    command = [
        "nvidia-smi",
        "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=3, check=True)
        values = [value.strip() for value in result.stdout.splitlines()[0].split(",")]
        name, utilization, memory_used, memory_total, temperature = values
        return {
            "name": name,
            "utilization": int(float(utilization)),
            "memory_used": int(float(memory_used)),
            "memory_total": int(float(memory_total)),
            "temperature": int(float(temperature)),
        }
    except (FileNotFoundError, IndexError, subprocess.SubprocessError, ValueError):
        return None


def latest_preview_image(preview_directory: Path | None) -> Path | None:
    if preview_directory is None or not preview_directory.is_dir():
        return None
    images = list(preview_directory.glob("*.png"))
    return max(images, key=lambda path: path.stat().st_mtime) if images else None


def read_preview_metadata(preview_directory: Path | None) -> dict[str, Any] | None:
    image_path = latest_preview_image(preview_directory)
    if image_path is None:
        return None
    metadata_path = image_path.with_suffix(".json")
    if not metadata_path.is_file():
        return None
    try:
        raw = json.loads(metadata_path.read_text(encoding="utf-8"))
        cells = raw.get("accepted_quadtree_cells", [])
        widths = [int(cell["width"]) for cell in cells]
        heights = [int(cell["height"]) for cell in cells]
        return {
            "distance_mm": float(raw["distance_mm"]),
            "confidence": float(raw.get("segmentation_confidence", 0.0)),
            "estimated_width_mm": float(raw.get("estimated_width_mm", 0.0)),
            "estimated_height_mm": float(raw.get("estimated_height_mm", 0.0)),
            "visible_area_mm2": float(raw.get("visible_area_mm2", 0.0)),
            "mask_pixel_count": int(raw.get("mask_pixel_count", 0)),
            "cell_width_px": round(median(widths)) if widths else 0,
            "cell_height_px": round(median(heights)) if heights else 0,
            "cell_count": len(cells),
            "modified_ns": image_path.stat().st_mtime_ns,
            "is_valid": bool(raw.get("is_valid", bool(cells))),
            "warnings": [str(warning) for warning in raw.get("warnings", [])],
        }
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def list_run_images(run_directory: Path) -> list[dict[str, float | int | str]]:
    artifacts: dict[str, Path] = {}
    for pattern in RUN_IMAGE_PATTERNS:
        for path in run_directory.glob(pattern):
            if path.is_file():
                artifacts[path.name] = path
    rows: list[dict[str, float | int | str]] = []
    for path in sorted(artifacts.values(), key=lambda item: item.stat().st_mtime, reverse=True):
        stat = path.stat()
        if path.name.startswith("train_batch"):
            kind = "Annotated training batch"
        elif path.name.startswith("val_batch"):
            kind = "Validation labels/predictions"
        elif path.name == "labels.jpg":
            kind = "Dataset label distribution"
        else:
            kind = "Training diagnostic"
        rows.append(
            {
                "name": path.name,
                "kind": kind,
                "size_kb": stat.st_size / 1024.0,
                "modified_ms": stat.st_mtime * 1000.0,
                "modified_ns": stat.st_mtime_ns,
                "url": f"/run-image/{path.name}?v={stat.st_mtime_ns}",
            }
        )
    return rows[:9]


def list_dataset_images(dataset_directory: Path | None) -> tuple[Path, ...]:
    if dataset_directory is None:
        return ()
    image_directory = dataset_directory / "images" / "train"
    if not image_directory.is_dir():
        return ()
    return tuple(
        sorted(
            path
            for path in image_directory.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
    )


def _polygon_area(polygon: list[list[float]]) -> float:
    if len(polygon) < 3:
        return 0.0
    closed_polygon = [*polygon, polygon[0]]
    return (
        abs(
            sum(
                first[0] * second[1] - second[0] * first[1]
                for first, second in pairwise(closed_polygon)
            )
        )
        / 2.0
    )


def read_dataset_sample(
    dataset_directory: Path, image_path: Path, index: int
) -> dict[str, Any] | None:
    label_path = dataset_directory / "labels" / "train" / f"{image_path.stem}.txt"
    if not label_path.is_file():
        return None
    polygons: list[list[list[float]]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        try:
            coordinates = [float(value) for value in values[1:]]
        except ValueError:
            continue
        if len(coordinates) < 6 or len(coordinates) % 2:
            continue
        polygons.append(
            [
                [coordinates[offset], coordinates[offset + 1]]
                for offset in range(0, len(coordinates), 2)
            ]
        )
    if not polygons:
        return None
    main_polygon = max(polygons, key=_polygon_area)
    stat = image_path.stat()
    return {
        "index": index,
        "name": image_path.name,
        "split": "train",
        "instances": len(polygons),
        "main_mask_fraction": _polygon_area(main_polygon),
        "main_polygon": main_polygon,
        "image_url": f"/dataset-image/{index}?v={stat.st_mtime_ns}",
    }


def build_training_status(
    run_directory: Path,
    total_epochs: int,
    preview_directory: Path | None = None,
    dataset_sample_count: int = 0,
) -> dict[str, Any]:
    results_path = run_directory / "results.csv"
    rows = read_training_results(results_path)
    current_epoch = int(float(rows[-1]["epoch"] or 0)) if rows else 0
    elapsed = float(rows[-1]["elapsed_seconds"] or 0.0) if rows else 0.0
    recent = rows[-6:]
    elapsed_samples = [float(row["elapsed_seconds"] or 0.0) for row in recent]
    differences = [end - start for start, end in pairwise(elapsed_samples)]
    positive_differences = [sample for sample in differences if sample > 0]
    epoch_seconds = (
        sum(positive_differences) / len(positive_differences)
        if positive_differences
        else (elapsed / current_epoch if current_epoch else None)
    )
    eta_seconds = (
        max(0, total_epochs - current_epoch) * epoch_seconds if epoch_seconds is not None else None
    )
    candidates = [row for row in rows if row["mask_map50_95"] is not None]
    best = max(candidates, key=lambda row: float(row["fitness"] or 0.0)) if candidates else None
    file_age = time.time() - results_path.stat().st_mtime if results_path.is_file() else math.inf
    if current_epoch >= total_epochs:
        state, state_label = "complete", "Training complete"
    elif file_age <= 15 * 60:
        state, state_label = "active", "GPU training active"
    else:
        state, state_label = "stale", "Waiting for next epoch"
    return {
        "state": state,
        "state_label": state_label,
        "run_directory": str(run_directory.resolve()),
        "current_epoch": current_epoch,
        "total_epochs": total_epochs,
        "progress_percent": min(100.0, current_epoch / total_epochs * 100.0),
        "elapsed_seconds": elapsed,
        "epoch_seconds": epoch_seconds,
        "eta_seconds": eta_seconds,
        "latest": rows[-1] if rows else None,
        "best": best,
        "history": rows,
        "gpu": read_gpu_status(),
        "preview": read_preview_metadata(preview_directory),
        "run_images": list_run_images(run_directory),
        "dataset_sample_count": dataset_sample_count,
    }


def make_handler(
    run_directory: Path,
    total_epochs: int,
    preview_directory: Path | None = None,
    dataset_directory: Path | None = None,
) -> type[BaseHTTPRequestHandler]:
    dataset_images = list_dataset_images(dataset_directory)

    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in {"/", "/index.html"}:
                self._send(DASHBOARD_HTML.encode(), "text/html; charset=utf-8")
            elif path == "/api/status":
                payload = json.dumps(
                    build_training_status(
                        run_directory,
                        total_epochs,
                        preview_directory,
                        len(dataset_images),
                    ),
                    allow_nan=False,
                ).encode()
                self._send(payload, "application/json; charset=utf-8")
            elif path.startswith("/api/dataset-sample/"):
                sample = self._dataset_sample(path)
                if sample is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                else:
                    self._send(
                        json.dumps(sample, allow_nan=False).encode(),
                        "application/json; charset=utf-8",
                    )
            elif path == "/preview.png":
                preview_path = latest_preview_image(preview_directory)
                if preview_path is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                else:
                    self._send(preview_path.read_bytes(), "image/png")
            elif path.startswith("/run-image/"):
                name = Path(unquote(path.removeprefix("/run-image/"))).name
                artifact_path = run_directory / name
                allowed_names = {str(item["name"]) for item in list_run_images(run_directory)}
                if name not in allowed_names or not artifact_path.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                else:
                    content_type = (
                        "image/png" if artifact_path.suffix.lower() == ".png" else "image/jpeg"
                    )
                    self._send(artifact_path.read_bytes(), content_type)
            elif path.startswith("/dataset-image/"):
                image_path = self._dataset_image(path)
                if image_path is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                else:
                    content_type = (
                        "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
                    )
                    self._send(image_path.read_bytes(), content_type)
            elif path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def _send(self, payload: bytes, content_type: str) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with contextlib.suppress(BrokenPipeError):
                self.wfile.write(payload)

        def _dataset_index(self, path: str, prefix: str) -> int | None:
            if not dataset_images:
                return None
            try:
                return int(path.removeprefix(prefix)) % len(dataset_images)
            except ValueError:
                return None

        def _dataset_image(self, path: str) -> Path | None:
            index = self._dataset_index(path, "/dataset-image/")
            return dataset_images[index] if index is not None else None

        def _dataset_sample(self, path: str) -> dict[str, Any] | None:
            if dataset_directory is None:
                return None
            index = self._dataset_index(path, "/api/dataset-sample/")
            if index is None:
                return None
            return read_dataset_sample(dataset_directory, dataset_images[index], index)

        def log_message(self, message_format: str, *args: object) -> None:
            return

    return DashboardHandler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve a local live YOLO training dashboard")
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--preview-directory", type=Path, default=Path("data/outputs/image-smoke"))
    parser.add_argument("--dataset-directory", type=Path, default=Path("data/openimages-generic"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.epochs <= 0:
        raise SystemExit("--epochs must be positive")
    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(
            args.run_directory,
            args.epochs,
            args.preview_directory,
            args.dataset_directory,
        ),
    )
    print(f"Training dashboard: http://{args.host}:{args.port}")
    print(f"Watching: {args.run_directory.resolve()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
