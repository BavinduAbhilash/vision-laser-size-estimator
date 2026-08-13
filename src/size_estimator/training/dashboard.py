# ruff: noqa: E501, RUF001
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import subprocess
import time
import webbrowser
from collections.abc import Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from size_estimator.training.image_measurement import (
    DEFAULT_MAX_UPLOAD_BYTES,
    ImageMeasurementError,
    ImageMeasurementService,
)
from size_estimator.training.measurement_ui import MEASUREMENT_UI_HTML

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


_LEGACY_DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Vision Model Training</title>
  <style>
    :root{color-scheme:dark;--bg:#07101f;--panel:#101d31;--line:#223654;--muted:#90a5c2;
      --text:#edf5ff;--cyan:#35d8ff;--green:#66e3a4;--amber:#ffc766;--pink:#ff76a9}
    *{box-sizing:border-box}[hidden]{display:none!important}body{margin:0;background:radial-gradient(circle at 80% -20%,#17355a 0,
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
    .error{color:#ff9aac;margin-top:10px}.measurement-workspace{margin-bottom:18px;border-color:#2d5777;
      background:linear-gradient(145deg,#12304aee,#0b1729ee)}.workspace-head{display:flex;justify-content:space-between;
      align-items:flex-start;gap:18px;margin-bottom:17px}.workspace-head h2{font-size:22px;margin:4px 0 5px}.model-pill{color:#07101f;
      background:var(--green);font-size:11px;font-weight:800;letter-spacing:.12em;padding:7px 10px;border-radius:999px;
      white-space:nowrap}.measure-layout{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(290px,.8fr);gap:16px}
    .dropzone{min-height:132px;border:1.5px dashed #3f7297;border-radius:13px;background:#071524;display:flex;
      flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:21px;cursor:pointer;transition:.2s}
    .dropzone:hover,.dropzone.dragging{border-color:var(--cyan);background:#0b2035;transform:translateY(-1px)}
    .dropzone strong{font-size:17px}.dropzone span{color:var(--muted);font-size:12px;margin-top:7px}.file-input{position:absolute;
      width:1px;height:1px;overflow:hidden;opacity:0}.measurement-stage{min-height:290px;margin-top:12px;border:1px solid var(--line);
      border-radius:12px;background:repeating-conic-gradient(#07111f 0 25%,#091526 0 50%) 0/22px 22px;display:flex;
      align-items:center;justify-content:center;overflow:hidden;position:relative}.measurement-stage img{width:100%;max-height:560px;
      object-fit:contain;display:block}.stage-empty{color:var(--muted);padding:30px;text-align:center}.measure-side{background:#091526;
      border:1px solid var(--line);border-radius:13px;padding:15px}.measure-control{display:block;margin-bottom:15px}.measure-control .row{
      display:flex;justify-content:space-between;align-items:center;gap:12px}.distance-inputs{display:grid;grid-template-columns:1fr 88px;
      gap:9px;align-items:center}.distance-inputs input[type=number]{margin:0}.button-row{display:grid;grid-template-columns:1fr auto;
      gap:9px;margin-top:4px}button,.download{border:0;border-radius:9px;padding:11px 14px;font:inherit;font-weight:750;cursor:pointer;
      text-decoration:none;text-align:center}.primary{background:linear-gradient(90deg,var(--cyan),#67e7b1);color:#04111c}.primary:disabled{
      cursor:not-allowed;opacity:.45}.download{background:#172b43;color:var(--text);border:1px solid var(--line)}.download[hidden]{display:none}
    .correction{width:100%;margin-top:9px;background:#10253b;color:var(--text);border:1px solid #315273}.correction:disabled{
      cursor:not-allowed;opacity:.42}.measurement-stage img.selecting{cursor:crosshair;outline:2px solid var(--cyan);outline-offset:-2px}
    .feedback-row{display:grid;grid-template-columns:130px 1fr;gap:9px;margin-top:9px}.feedback-row select{margin:0;
      background:#07111f;color:var(--text);border:1px solid #315273;border-radius:9px;padding:10px}.feedback-note{margin-top:7px;
      color:var(--muted);font-size:11px;line-height:1.4}
    .measure-status{min-height:21px;margin:12px 0;color:var(--muted)}.measure-status.busy{color:var(--cyan)}.measure-status.failed{color:#ff9aac}
    .measure-result-grid{display:grid;grid-template-columns:1fr 1fr;gap:9px}.measure-result{background:#07111f;border-radius:10px;padding:11px;
      min-width:0}.measure-result span,.measure-result small{display:block;color:var(--muted);font-size:11px}.measure-result b{display:block;
      font-size:19px;margin:4px 0;overflow:hidden;text-overflow:ellipsis}.object-result{grid-column:1/-1}.measurement-detail{font-size:12px;
      color:var(--muted);line-height:1.55;margin-top:12px}.measurement-warning{display:none;margin-top:12px;padding:11px;border-radius:9px;
      color:#ffe1a6;background:#402c124f;border:1px solid #725326;font-size:12px;line-height:1.45}.measurement-warning.visible{display:block}
    @media(max-width:800px){.grid{grid-template-columns:1fr 1fr}.panels,.measure-layout{grid-template-columns:1fr}}
    @media(max-width:800px){.distance-panels{grid-template-columns:1fr}.gallery{grid-template-columns:1fr 1fr}}
    @media(max-width:480px){.grid,.gallery{grid-template-columns:1fr}.top{align-items:flex-start;flex-direction:column}.controls{grid-template-columns:1fr}}
  </style>
</head>
<body><main>
  <div class="top"><div><div class="eyebrow">Distance-aware segmentation</div><h1>Object measurement lab</h1>
    <div class="sub">Upload measurement + live model training · auto-refreshes every 5 seconds</div></div>
    <div id="status" class="status"><span class="dot"></span><span>Connecting…</span></div></div>
  <section id="measurementWorkspace" class="panel measurement-workspace" data-testid="measurement-workspace">
    <div class="workspace-head"><div><div class="eyebrow">Interactive inference</div>
      <h2>Upload an image and measure its main object</h2>
      <div class="sub">The trained model, open-world YOLOE, and validated everyday-object model propose a main object. Frozen conservative gates select the mask, then SAM2 sharpens an agreeing object box. Click correction remains available for ambiguity. Change distance afterward without rerunning inference.</div></div>
      <span class="model-pill">VALIDATED THREE-SOURCE</span></div>
    <div class="measure-layout">
      <div><label id="dropZone" class="dropzone" for="uploadInput" data-testid="image-dropzone">
        <input id="uploadInput" class="file-input" type="file" accept="image/jpeg,image/png,image/webp" data-testid="image-upload">
        <strong>Drop an image here or click to browse</strong><span>JPEG, PNG, or WebP · maximum 20 MB</span></label>
        <div class="measurement-stage"><div id="stageEmpty" class="stage-empty">Your model-annotated image will appear here with the main-object outline and distance-based squares.</div>
          <img id="measurementImage" alt="Uploaded image with real-model object mask and measurement squares" hidden></div></div>
      <div class="measure-side">
        <label class="measure-control"><span class="row"><span class="label">Injected distance (laser separate)</span><b id="uploadDistanceLabel">0.75 m</b></span>
          <span class="distance-inputs"><input id="uploadDistanceRange" type="range" min="0.01" max="10" step="0.01" value="0.75" data-testid="measurement-distance-range">
          <input id="uploadDistanceInput" type="number" min="0.01" max="10" step="0.01" value="0.75" aria-label="Injected distance in meters" data-testid="measurement-distance-input"></span></label>
        <label class="measure-control"><span class="row"><span class="label">Physical square side</span><b>millimeters</b></span>
          <input id="uploadCellInput" type="number" min="0.1" max="1000" step="0.1" value="12" aria-label="Physical square side in millimeters"></label>
        <div class="button-row"><button id="analyzeButton" class="primary" type="button" disabled data-testid="analyze-upload">Identify main object &amp; measure</button>
          <a id="downloadMeasurement" class="download" href="#" download="object-measurement.jpg" hidden>Download</a></div>
        <button id="refineButton" class="correction" type="button" disabled>Correct mask: click the main object</button>
        <div class="feedback-row"><select id="feedbackSplit" aria-label="Target dataset split">
          <option value="train">Training</option><option value="val">Validation</option><option value="test">Final test</option></select>
          <button id="approveButton" class="correction" type="button" disabled data-testid="approve-mask">Approve mask for learning</button></div>
        <div id="feedbackStatus" class="feedback-note">Correct an outline if needed, then approve it. Final-test images must never be used for training.</div>
        <div id="measurementStatus" class="measure-status" role="status" aria-live="polite">Loading model configuration…</div>
        <div class="measure-result-grid" aria-live="polite">
          <div class="measure-result object-result"><span>Main object selected</span><b id="measuredObject">—</b><small id="measuredConfidence">Upload an image to run inference</small></div>
          <div class="measure-result"><span>Estimated width</span><b id="measuredWidth">—</b><small id="measuredWidthAlt">—</small></div>
          <div class="measure-result"><span>Estimated height</span><b id="measuredHeight">—</b><small id="measuredHeightAlt">—</small></div>
          <div class="measure-result"><span>Visible surface area</span><b id="measuredArea">—</b><small id="measuredAreaAlt">—</small></div>
          <div class="measure-result"><span>Distance grid</span><b id="measuredGrid">—</b><small id="measuredCells">—</small></div></div>
        <div id="measurementDetail" class="measurement-detail">Supported distance: 0.01–10.00 m. Segmentation is learned; physical sizing uses calibrated pinhole projection.</div>
        <div id="measurementWarnings" class="measurement-warning"></div>
      </div>
    </div>
  </section>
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
let selectedUpload=null,uploadedImageId=null,measurementRequest=0,remeasureTimer=null,modelReady=false,localPreviewUrl=null,pointCorrectionAvailable=false,refineMode=false,currentMaskAvailable=false;
function measureDistance(){return +$('uploadDistanceInput').value}
function measureCellSize(){return +$('uploadCellInput').value}
function validMeasureControls(){const d=measureDistance(),c=measureCellSize();return Number.isFinite(d)&&d>=.01&&d<=10&&Number.isFinite(c)&&c>=.1&&c<=1000}
function formatLength(mm){if(mm>=1000)return (mm/1000).toFixed(3)+' m';if(mm>=10)return mm.toFixed(1)+' mm';return mm.toFixed(2)+' mm'}
function formatArea(mm2){if(mm2>=1e6)return (mm2/1e6).toFixed(3)+' m²';return (mm2/100).toFixed(2)+' cm²'}
function setMeasureStatus(message,state=''){$('measurementStatus').textContent=message;$('measurementStatus').className='measure-status '+state}
function showLocalPreview(file){if(localPreviewUrl)URL.revokeObjectURL(localPreviewUrl);localPreviewUrl=URL.createObjectURL(file);
  $('measurementImage').src=localPreviewUrl;$('measurementImage').hidden=false;$('stageEmpty').hidden=true}
function renderMeasurement(result){uploadedImageId=result.image_id;$('measurementImage').src=result.annotated_url+'?v='+result.render_id;
  $('measurementImage').hidden=false;$('stageEmpty').hidden=true;$('downloadMeasurement').href=result.annotated_url;
  $('downloadMeasurement').download=result.filename.replace(/\.[^.]+$/,'')+'-measurement.jpg';$('downloadMeasurement').hidden=false;$('refineButton').disabled=!(uploadedImageId&&pointCorrectionAvailable);
  currentMaskAvailable=result.mask_pixel_count>0;$('approveButton').disabled=!(uploadedImageId&&currentMaskAvailable);
  const source=result.model_source==='trained-yolo'?'trained YOLO':result.model_source==='yoloe-open-vocabulary-refinement'?'YOLOE open-vocabulary refinement':result.model_source==='coco-yolo26m-everyday-object'?'validated everyday-object model':result.model_source==='sam2-box-refinement'?'SAM2 box refinement':result.model_source==='sam2-zero-shot-fallback'?'SAM2 zero-shot fallback':result.model_source==='sam2-point-prompt'||result.model_source==='sam2-point-selection'?'user-guided SAM2':result.model_source||'configured segmenter';
  if(result.detected){$('measuredObject').textContent=result.class_name||'object';$('measuredConfidence').textContent=(result.confidence*100).toFixed(1)+'% model score · '+(result.quality_score*100).toFixed(1)+'% quality · '+source;
    $('measuredWidth').textContent=formatLength(result.estimated_width_mm);$('measuredWidthAlt').textContent=(result.estimated_width_mm/10).toFixed(2)+' cm';
    $('measuredHeight').textContent=formatLength(result.estimated_height_mm);$('measuredHeightAlt').textContent=(result.estimated_height_mm/10).toFixed(2)+' cm';
    $('measuredArea').textContent=formatArea(result.visible_area_mm2);$('measuredAreaAlt').textContent=result.visible_area_mm2.toFixed(1)+' mm²';
    $('measuredGrid').textContent=result.cell_width_px+'×'+result.cell_height_px+' px';$('measuredCells').textContent=result.cell_count.toLocaleString()+' cells · '+result.cell_size_mm.toFixed(1)+' mm physical side';
    setMeasureStatus('Measured at '+result.distance_m.toFixed(2)+' m'+(result.inference_reused?' · existing mask reused':' · '+source+' inference complete'))
  }else{$('measuredObject').textContent=result.quality_rejected?'Outline shown; size withheld':'No object detected';$('measuredConfidence').textContent=result.quality_rejected?'The tentative outline remains visible, but it failed the geometry-aware measurement gate':'Try a clearer image or select a more prominent subject';
    ['measuredWidth','measuredHeight','measuredArea','measuredGrid'].forEach(id=>$(id).textContent='—');
    ['measuredWidthAlt','measuredHeightAlt','measuredAreaAlt','measuredCells'].forEach(id=>$(id).textContent='—');setMeasureStatus(result.quality_rejected?'Tentative mask shown · physical measurement withheld':'No main object was detected','failed')}
  $('measurementDetail').textContent=result.filename+' · '+result.image_width+'×'+result.image_height+' px · mask '+(result.mask_fraction*100).toFixed(1)+'% of frame · '+result.method+(result.selection_reason?' · '+result.selection_reason:'');
  const warnings=result.warnings||[];$('measurementWarnings').textContent=warnings.join(' • ');$('measurementWarnings').className='measurement-warning '+(warnings.length?'visible':'')}
async function responseJson(response){let payload={};try{payload=await response.json()}catch(e){}if(!response.ok)throw Error(payload.error||'Request failed ('+response.status+')');return payload}
async function analyzeSelected(){if(!selectedUpload||!modelReady||!validMeasureControls())return;const request=++measurementRequest;
  $('analyzeButton').disabled=true;setMeasureStatus('Loading the trained model and identifying the main object…','busy');
  try{const query=new URLSearchParams({distance_m:String(measureDistance()),cell_size_mm:String(measureCellSize())});
    const response=await fetch('/api/measurement/upload?'+query,{method:'POST',headers:{'Content-Type':selectedUpload.type||'application/octet-stream','X-Filename':encodeURIComponent(selectedUpload.name)},body:selectedUpload});
    const result=await responseJson(response);if(request!==measurementRequest)return;renderMeasurement(result)
  }catch(e){if(request===measurementRequest)setMeasureStatus(e.message,'failed')}finally{if(request===measurementRequest)$('analyzeButton').disabled=!(selectedUpload&&modelReady)}}
async function remeasureUpload(){if(!uploadedImageId||!validMeasureControls())return;const request=++measurementRequest;setMeasureStatus('Recalculating projection and distance-based squares…','busy');
  try{const response=await fetch('/api/measurement/remeasure',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image_id:uploadedImageId,distance_m:measureDistance(),cell_size_mm:measureCellSize()})});
    const result=await responseJson(response);if(request===measurementRequest)renderMeasurement(result)
  }catch(e){if(request===measurementRequest)setMeasureStatus(e.message,'failed')}}
function scheduleRemeasure(){clearTimeout(remeasureTimer);if(uploadedImageId&&validMeasureControls())remeasureTimer=setTimeout(remeasureUpload,220)}
function selectUpload(file){const allowed=['image/jpeg','image/png','image/webp'];if(!file)return;if(file.type&&!allowed.includes(file.type)){setMeasureStatus('Choose a JPEG, PNG, or WebP image.','failed');return}
  selectedUpload=file;uploadedImageId=null;refineMode=false;currentMaskAvailable=false;$('measurementImage').classList.remove('selecting');$('refineButton').disabled=true;$('approveButton').disabled=true;$('approveButton').textContent='Approve mask for learning';$('downloadMeasurement').hidden=true;$('analyzeButton').disabled=!modelReady;showLocalPreview(file);
  $('feedbackStatus').textContent='Correct an outline if needed, then approve it. Final-test images must never be used for training.';
  setMeasureStatus(file.name+' selected · starting real-model inference…','busy');analyzeSelected()}
function syncUploadDistance(source){if(source==='range')$('uploadDistanceInput').value=(+$('uploadDistanceRange').value).toFixed(2);else if(Number.isFinite(measureDistance()))$('uploadDistanceRange').value=String(Math.max(.01,Math.min(10,measureDistance())));
  if(Number.isFinite(measureDistance()))$('uploadDistanceLabel').textContent=measureDistance().toFixed(2)+' m';scheduleRemeasure()}
async function configureMeasurement(){try{const config=await responseJson(await fetch('/api/measurement/config',{cache:'no-store'}));modelReady=!!config.ready;
  pointCorrectionAvailable=!!config.point_correction_available;setMeasureStatus(config.message,modelReady?'':'failed');if(!selectedUpload)$('feedbackStatus').textContent=(config.feedback_count||0)+' approved target-domain example(s) saved locally. Correct an outline if needed, then approve it.';$('analyzeButton').disabled=!(selectedUpload&&modelReady)}catch(e){modelReady=false;pointCorrectionAvailable=false;setMeasureStatus('Measurement service unavailable: '+e.message,'failed')}}
function setRefineMode(enabled){refineMode=enabled&&!!uploadedImageId&&pointCorrectionAvailable;$('measurementImage').classList.toggle('selecting',refineMode);
  $('refineButton').textContent=refineMode?'Now click the main object in the image':'Correct mask: click the main object';if(refineMode)setMeasureStatus('Click one point inside the main object.','busy')}
async function refineAtEvent(event){if(!refineMode||!uploadedImageId)return;const image=$('measurementImage'),rect=image.getBoundingClientRect(),nw=image.naturalWidth,nh=image.naturalHeight;
  if(!nw||!nh)return;const scale=Math.min(rect.width/nw,rect.height/nh),contentW=nw*scale,contentH=nh*scale,offsetX=(rect.width-contentW)/2,offsetY=(rect.height-contentH)/2;
  const x=(event.clientX-rect.left-offsetX)/contentW,y=(event.clientY-rect.top-offsetY)/contentH;if(x<0||x>1||y<0||y>1){setMeasureStatus('Click inside the visible image, not the letterbox area.','failed');return}
  const request=++measurementRequest;setRefineMode(false);$('refineButton').disabled=true;setMeasureStatus('SAM2 is tracing the object you clicked…','busy');
  try{const response=await fetch('/api/measurement/refine',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image_id:uploadedImageId,x_fraction:x,y_fraction:y,distance_m:measureDistance(),cell_size_mm:measureCellSize()})});
    const result=await responseJson(response);if(request===measurementRequest)renderMeasurement(result)}catch(e){if(request===measurementRequest)setMeasureStatus(e.message,'failed')}finally{if(request===measurementRequest)$('refineButton').disabled=!(uploadedImageId&&pointCorrectionAvailable)}}
async function approveFeedback(){if(!uploadedImageId||!currentMaskAvailable)return;const button=$('approveButton');button.disabled=true;
  $('feedbackStatus').textContent='Saving the approved image and mask…';try{const response=await fetch('/api/measurement/feedback',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image_id:uploadedImageId,split:$('feedbackSplit').value})});
    const result=await responseJson(response);$('feedbackStatus').textContent=result.message+' '+result.feedback_count+' approved example(s) saved.';button.textContent='Update approved mask'}catch(e){$('feedbackStatus').textContent=e.message}finally{button.disabled=!(uploadedImageId&&currentMaskAvailable)}}
const dropZone=$('dropZone');$('uploadInput').addEventListener('change',event=>selectUpload(event.target.files?.[0]));dropZone.addEventListener('dragover',event=>{event.preventDefault();dropZone.classList.add('dragging')});
dropZone.addEventListener('dragleave',()=>dropZone.classList.remove('dragging'));dropZone.addEventListener('drop',event=>{event.preventDefault();dropZone.classList.remove('dragging');selectUpload(event.dataTransfer?.files?.[0])});
$('analyzeButton').addEventListener('click',analyzeSelected);$('uploadDistanceRange').addEventListener('input',()=>syncUploadDistance('range'));
$('uploadDistanceInput').addEventListener('input',()=>syncUploadDistance('number'));$('uploadCellInput').addEventListener('input',scheduleRemeasure);
$('refineButton').addEventListener('click',()=>setRefineMode(!refineMode));$('measurementImage').addEventListener('click',refineAtEvent);$('approveButton').addEventListener('click',approveFeedback);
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
  configureMeasurement();refresh();drawProjection();setInterval(refresh,5000);addEventListener('resize',()=>{drawProjection();refresh()});
</script></body></html>"""

DASHBOARD_HTML = MEASUREMENT_UI_HTML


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
    measurement_service: ImageMeasurementService | None = None,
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
            elif path == "/api/measurement/config":
                config = (
                    measurement_service.describe()
                    if measurement_service is not None
                    else {"ready": False, "message": "Image measurement is not configured."}
                )
                self._send_json(config)
            elif path.startswith("/measurement-image/"):
                render_id = Path(path.removeprefix("/measurement-image/")).stem
                render_payload = (
                    measurement_service.render_image(render_id)
                    if measurement_service is not None
                    else None
                )
                if render_payload is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                else:
                    self._send(render_payload, "image/jpeg")
            elif path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if not self._same_origin():
                self._discard_body(DEFAULT_MAX_UPLOAD_BYTES)
                self._send_json({"error": "Cross-origin requests are not allowed."}, 403)
                return
            if measurement_service is None:
                self._send_json({"error": "Image measurement is not configured."}, 503)
                return
            parsed = urlparse(self.path)
            try:
                if parsed.path == "/api/measurement/upload":
                    content_type = self.headers.get("Content-Type", "").split(";", 1)[0].lower()
                    if content_type not in {
                        "image/jpeg",
                        "image/png",
                        "image/webp",
                        "application/octet-stream",
                    }:
                        raise ImageMeasurementError("Upload a JPEG, PNG, or WebP image.")
                    payload = self._read_body(measurement_service.max_upload_bytes)
                    query = parse_qs(parsed.query)
                    distance_m = self._query_float(query, "distance_m")
                    default_cell = float(measurement_service.describe()["default_cell_size_mm"])
                    cell_size_mm = self._query_float(
                        query,
                        "cell_size_mm",
                        default=default_cell,
                    )
                    filename = unquote(self.headers.get("X-Filename", "uploaded-image"))
                    result = measurement_service.analyze(
                        payload,
                        filename,
                        distance_m,
                        cell_size_mm,
                    )
                    self._send_json(result)
                elif parsed.path == "/api/measurement/remeasure":
                    payload = self._read_body(16 * 1024)
                    try:
                        request = json.loads(payload)
                        if not isinstance(request, dict):
                            raise TypeError
                        image_id = str(request["image_id"])
                        distance_m = float(request["distance_m"])
                        cell_size_mm = float(request["cell_size_mm"])
                    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                        raise ImageMeasurementError("Invalid distance update request.") from error
                    result = measurement_service.remeasure(
                        image_id,
                        distance_m,
                        cell_size_mm,
                    )
                    self._send_json(result)
                elif parsed.path == "/api/measurement/refine":
                    payload = self._read_body(16 * 1024)
                    try:
                        request = json.loads(payload)
                        if not isinstance(request, dict):
                            raise TypeError
                        image_id = str(request["image_id"])
                        x_fraction = float(request["x_fraction"])
                        y_fraction = float(request["y_fraction"])
                        distance_m = float(request["distance_m"])
                        cell_size_mm = float(request["cell_size_mm"])
                    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                        raise ImageMeasurementError("Invalid mask-correction request.") from error
                    result = measurement_service.refine(
                        image_id,
                        x_fraction,
                        y_fraction,
                        distance_m,
                        cell_size_mm,
                    )
                    self._send_json(result)
                elif parsed.path == "/api/measurement/feedback":
                    payload = self._read_body(16 * 1024)
                    try:
                        request = json.loads(payload)
                        if not isinstance(request, dict):
                            raise TypeError
                        image_id = str(request["image_id"])
                        split = str(request["split"])
                    except (KeyError, TypeError, json.JSONDecodeError) as error:
                        raise ImageMeasurementError("Invalid mask-approval request.") from error
                    self._send_json(measurement_service.save_feedback(image_id, split))
                else:
                    self._send_json({"error": "Endpoint not found."}, 404)
            except ImageMeasurementError as error:
                self._send_json({"error": str(error)}, error.status_code)
            except (FileNotFoundError, RuntimeError) as error:
                self._send_json({"error": str(error)}, 503)
            except Exception:
                self._send_json({"error": "Image measurement failed unexpectedly."}, 500)

        def _send(
            self,
            payload: bytes,
            content_type: str,
            status: int | HTTPStatus = HTTPStatus.OK,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            with contextlib.suppress(BrokenPipeError):
                self.wfile.write(payload)

        def _send_json(
            self,
            payload: dict[str, Any],
            status: int | HTTPStatus = HTTPStatus.OK,
        ) -> None:
            self._send(
                json.dumps(payload, allow_nan=False).encode(),
                "application/json; charset=utf-8",
                status,
            )

        def _read_body(self, maximum_bytes: int) -> bytes:
            try:
                content_length = int(self.headers.get("Content-Length", ""))
            except ValueError as error:
                raise ImageMeasurementError("A valid Content-Length header is required.") from error
            if content_length <= 0:
                raise ImageMeasurementError("The request body is empty.")
            if content_length > maximum_bytes:
                raise ImageMeasurementError("The request body is too large.", status_code=413)
            payload = self.rfile.read(content_length)
            if len(payload) != content_length:
                raise ImageMeasurementError("The request body was incomplete.")
            return payload

        def _discard_body(self, maximum_bytes: int) -> None:
            """Drain a bounded rejected request body so Windows does not reset the response."""
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return
            if 0 < content_length <= maximum_bytes:
                self.rfile.read(content_length)

        @staticmethod
        def _query_float(
            query: dict[str, list[str]],
            name: str,
            *,
            default: float | None = None,
        ) -> float:
            values = query.get(name)
            if not values:
                if default is not None:
                    return default
                raise ImageMeasurementError(f"Missing {name} parameter.")
            try:
                return float(values[-1])
            except ValueError as error:
                raise ImageMeasurementError(f"Invalid {name} parameter.") from error

        def _same_origin(self) -> bool:
            origin = self.headers.get("Origin")
            if not origin:
                return True
            return urlparse(origin).netloc == self.headers.get("Host")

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
    parser = argparse.ArgumentParser(
        description="Serve the local object image measurement interface"
    )
    parser.add_argument(
        "--run-directory",
        type=Path,
        default=Path("runs/segment/openimages-generic-v1-2"),
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3001)
    parser.add_argument("--preview-directory", type=Path, default=Path("data/outputs/live-model"))
    parser.add_argument("--dataset-directory", type=Path, default=Path("data/openimages-generic"))
    parser.add_argument("--model", type=Path, default=Path("models/yolo-seg.pt"))
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("configs/calibration.example.yaml"),
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument(
        "--refinement-model",
        type=Path,
        default=Path("models/yoloe-26s-seg-pf.pt"),
    )
    parser.add_argument("--refinement-confidence", type=float, default=0.05)
    parser.add_argument("--everyday-model", type=Path, default=Path("models/yolo26m-seg.pt"))
    parser.add_argument(
        "--everyday-selector",
        type=Path,
        default=Path("models/everyday-object-selector.json"),
    )
    parser.add_argument("--everyday-confidence", type=float, default=0.025)
    parser.add_argument("--no-everyday-candidate", action="store_true")
    parser.add_argument("--minimum-primary-containment", type=float, default=0.8)
    parser.add_argument("--no-full-candidate-comparison", action="store_true")
    parser.add_argument("--minimum-competing-confidence-advantage", type=float, default=0.5)
    parser.add_argument("--maximum-competing-quality-deficit", type=float, default=0.1)
    parser.add_argument("--maximum-competing-area-ratio", type=float, default=3.0)
    parser.add_argument("--fallback-model", type=Path, default=Path("models/sam2.1_t.pt"))
    parser.add_argument("--fallback-confidence", type=float, default=0.8)
    parser.add_argument("--no-box-refinement", action="store_true")
    parser.add_argument("--minimum-box-agreement", type=float, default=0.5)
    parser.add_argument("--minimum-box-area-ratio", type=float, default=0.85)
    parser.add_argument("--maximum-box-area-ratio", type=float, default=1.2)
    parser.add_argument("--max-upload-mb", type=float, default=20.0)
    parser.add_argument("--feedback-directory", type=Path, default=Path("data/feedback"))
    parser.add_argument("--open-browser", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.epochs <= 0:
        raise SystemExit("--epochs must be positive")
    if not 0.0 <= args.confidence <= 1.0:
        raise SystemExit("--confidence must be between zero and one")
    if not 0.0 <= args.fallback_confidence <= 1.0:
        raise SystemExit("--fallback-confidence must be between zero and one")
    if not 0.0 <= args.refinement_confidence <= 1.0:
        raise SystemExit("--refinement-confidence must be between zero and one")
    if not 0.0 <= args.everyday_confidence <= 1.0:
        raise SystemExit("--everyday-confidence must be between zero and one")
    if not 0.0 <= args.minimum_primary_containment <= 1.0:
        raise SystemExit("--minimum-primary-containment must be between zero and one")
    if not 0.0 <= args.minimum_competing_confidence_advantage <= 1.0:
        raise SystemExit("--minimum-competing-confidence-advantage must be between zero and one")
    if not 0.0 <= args.maximum_competing_quality_deficit <= 1.0:
        raise SystemExit("--maximum-competing-quality-deficit must be between zero and one")
    if args.maximum_competing_area_ratio <= 0.0:
        raise SystemExit("--maximum-competing-area-ratio must be positive")
    if not 0.0 <= args.minimum_box_agreement <= 1.0:
        raise SystemExit("--minimum-box-agreement must be between zero and one")
    if (
        args.minimum_box_area_ratio <= 0.0
        or args.maximum_box_area_ratio < args.minimum_box_area_ratio
    ):
        raise SystemExit("Box-refinement area-ratio bounds are invalid")
    if args.max_upload_mb <= 0.0:
        raise SystemExit("--max-upload-mb must be positive")
    measurement_service = ImageMeasurementService(
        model_path=args.model,
        calibration_path=args.calibration,
        device=args.device,
        confidence_threshold=args.confidence,
        refinement_model_path=args.refinement_model,
        refinement_confidence_threshold=args.refinement_confidence,
        everyday_candidate_enabled=not args.no_everyday_candidate,
        everyday_model_path=args.everyday_model,
        everyday_selector_path=args.everyday_selector,
        everyday_confidence_threshold=args.everyday_confidence,
        minimum_primary_containment=args.minimum_primary_containment,
        always_compare_refinement=not args.no_full_candidate_comparison,
        minimum_competing_confidence_advantage=(args.minimum_competing_confidence_advantage),
        maximum_competing_quality_deficit=args.maximum_competing_quality_deficit,
        maximum_competing_area_ratio=args.maximum_competing_area_ratio,
        fallback_model_path=args.fallback_model,
        fallback_confidence_threshold=args.fallback_confidence,
        box_refinement_enabled=not args.no_box_refinement,
        minimum_box_refinement_agreement=args.minimum_box_agreement,
        minimum_box_refinement_area_ratio=args.minimum_box_area_ratio,
        maximum_box_refinement_area_ratio=args.maximum_box_area_ratio,
        max_upload_bytes=int(args.max_upload_mb * 1024 * 1024),
        feedback_directory=args.feedback_directory,
    )
    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(
            args.run_directory,
            args.epochs,
            args.preview_directory,
            args.dataset_directory,
            measurement_service,
        ),
    )
    print(f"Object measurement UI: http://{args.host}:{args.port}")
    print(f"Model: {args.model.resolve()} ({args.device})")
    print(f"Watching: {args.run_directory.resolve()}")
    if args.open_browser:
        browser_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
        webbrowser.open(f"http://{browser_host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
