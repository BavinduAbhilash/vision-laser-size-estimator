# ruff: noqa: E501
"""Focused browser interface for image-based object measurement."""

MEASUREMENT_UI_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Object Size Estimator</title>
  <style>
    :root {
      color-scheme: dark;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      --page: #080d14;
      --panel: #101721;
      --panel-strong: #151e2a;
      --line: #263447;
      --muted: #8d9aad;
      --text: #f6f8fb;
      --accent: #56e6c1;
      --accent-dark: #123e36;
      --danger: #ff8e99;
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background: var(--page);
      color: var(--text);
    }
    button, input { font: inherit; }
    .shell {
      width: min(1260px, calc(100% - 32px));
      margin: 0 auto;
      padding: 32px 0 48px;
    }
    header {
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      gap: 24px;
      margin-bottom: 22px;
    }
    h1 { margin: 0; font-size: clamp(1.7rem, 3vw, 2.4rem); letter-spacing: -0.04em; }
    header p { margin: 8px 0 0; color: var(--muted); }
    .status {
      display: flex;
      align-items: center;
      gap: 8px;
      color: var(--muted);
      font-size: .9rem;
      white-space: nowrap;
    }
    .status-dot {
      width: 9px;
      height: 9px;
      border-radius: 50%;
      background: var(--muted);
      box-shadow: 0 0 0 4px rgba(141, 154, 173, .12);
    }
    .status.ready .status-dot {
      background: var(--accent);
      box-shadow: 0 0 0 4px rgba(86, 230, 193, .12);
    }
    .status.error { color: var(--danger); }
    .status.error .status-dot { background: var(--danger); }
    .workspace {
      display: grid;
      grid-template-columns: minmax(0, 1.6fr) minmax(320px, .8fr);
      gap: 20px;
    }
    .card {
      border: 1px solid var(--line);
      border-radius: 18px;
      background: var(--panel);
      overflow: hidden;
    }
    .visual-card { min-height: 650px; display: flex; flex-direction: column; }
    .card-heading {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      padding: 18px 20px;
      border-bottom: 1px solid var(--line);
    }
    .card-heading h2 { margin: 0; font-size: 1rem; }
    .heading-actions { display: flex; align-items: center; gap: 14px; }
    .heading-actions > span { color: var(--muted); font-size: .82rem; }
    .replace-image {
      padding: 8px 12px;
      border: 1px solid var(--line);
      border-radius: 9px;
      background: var(--panel-strong);
      color: var(--text);
      font-size: .8rem;
      font-weight: 650;
      cursor: pointer;
      transition: border-color .15s ease, background .15s ease;
    }
    .replace-image:hover { border-color: var(--accent); background: var(--accent-dark); }
    .replace-image[hidden] { display: none; }
    .viewer {
      position: relative;
      display: grid;
      place-items: center;
      flex: 1;
      min-height: 500px;
      padding: 18px;
      background-color: #0b1119;
      background-image:
        linear-gradient(45deg, #0e1723 25%, transparent 25%),
        linear-gradient(-45deg, #0e1723 25%, transparent 25%),
        linear-gradient(45deg, transparent 75%, #0e1723 75%),
        linear-gradient(-45deg, transparent 75%, #0e1723 75%);
      background-size: 28px 28px;
      background-position: 0 0, 0 14px, 14px -14px, -14px 0;
    }
    .viewer img {
      display: none;
      max-width: 100%;
      max-height: 620px;
      object-fit: contain;
      border-radius: 8px;
    }
    .viewer.has-image img { display: block; }
    .viewer.has-image .empty-state { display: none; }
    .empty-state { width: min(430px, 100%); text-align: center; }
    .upload-zone {
      display: grid;
      place-items: center;
      min-height: 220px;
      padding: 28px;
      border: 1px dashed #46576c;
      border-radius: 15px;
      background: rgba(16, 23, 33, .9);
      cursor: pointer;
      transition: border-color .15s ease, background .15s ease;
    }
    .upload-zone:hover, .upload-zone.dragging {
      border-color: var(--accent);
      background: rgba(18, 62, 54, .52);
    }
    .upload-zone strong { display: block; margin-bottom: 7px; font-size: 1.05rem; }
    .upload-zone small { color: var(--muted); }
    #image-upload { position: absolute; width: 1px; height: 1px; opacity: 0; pointer-events: none; }
    .image-note {
      min-height: 55px;
      padding: 13px 20px;
      border-top: 1px solid var(--line);
      color: var(--muted);
      font-size: .86rem;
      line-height: 1.5;
    }
    .controls { display: flex; flex-direction: column; gap: 20px; }
    .control-card { padding: 22px; }
    .control-card h2 { margin: 0 0 6px; font-size: 1.05rem; }
    .control-card > p { margin: 0 0 22px; color: var(--muted); font-size: .88rem; line-height: 1.5; }
    .distance-readout {
      display: flex;
      align-items: baseline;
      gap: 8px;
      margin-bottom: 16px;
    }
    .distance-readout input {
      width: 130px;
      padding: 10px 12px;
      border: 1px solid var(--line);
      border-radius: 10px;
      outline: none;
      background: #0a111a;
      color: var(--text);
      font-size: 1.55rem;
      font-weight: 700;
    }
    .distance-readout input:focus { border-color: var(--accent); }
    .distance-readout span { color: var(--muted); font-size: 1rem; }
    input[type="range"] {
      width: 100%;
      accent-color: var(--accent);
      cursor: pointer;
    }
    .range-labels { display: flex; justify-content: space-between; margin-top: 8px; color: var(--muted); font-size: .75rem; }
    .measurements { padding: 22px; }
    .measurements h2 { margin: 0 0 18px; font-size: 1.05rem; }
    .object-name {
      margin-bottom: 18px;
      padding-bottom: 18px;
      border-bottom: 1px solid var(--line);
    }
    .object-name small, .metric small { display: block; margin-bottom: 7px; color: var(--muted); }
    .object-name strong { font-size: 1.45rem; text-transform: capitalize; }
    .metric-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    .metric {
      min-height: 108px;
      padding: 14px;
      border: 1px solid var(--line);
      border-radius: 12px;
      background: var(--panel-strong);
    }
    .metric strong { display: block; font-size: 1.25rem; }
    .metric span { display: block; margin-top: 5px; color: var(--muted); font-size: .78rem; }
    .message {
      display: none;
      margin-top: 16px;
      padding: 12px 14px;
      border-radius: 10px;
      background: rgba(255, 142, 153, .09);
      color: var(--danger);
      font-size: .84rem;
      line-height: 1.45;
    }
    .message.visible { display: block; }
    .loading::after {
      content: "";
      position: absolute;
      width: 34px;
      height: 34px;
      border: 3px solid rgba(255,255,255,.2);
      border-top-color: var(--accent);
      border-radius: 50%;
      animation: spin .7s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    @media (max-width: 860px) {
      .workspace { grid-template-columns: 1fr; }
      .visual-card { min-height: 500px; }
      .viewer { min-height: 390px; }
    }
    @media (max-width: 520px) {
      .shell { width: min(100% - 20px, 1260px); padding-top: 20px; }
      header { align-items: flex-start; flex-direction: column; }
      .metric-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body data-testid="measurement-ui">
  <main class="shell">
    <header>
      <div>
        <h1>Object size estimator</h1>
        <p>Upload an image, set its distance, and inspect the detected boundary and measurements.</p>
      </div>
      <div id="system-status" class="status" role="status" aria-live="polite">
        <span class="status-dot"></span><span id="system-status-text">Checking model</span>
      </div>
    </header>

    <section class="workspace">
      <article class="card visual-card">
        <div class="card-heading">
          <h2>Detected mask</h2>
          <div class="heading-actions">
            <span>Boundary and distance grid</span>
            <label id="replace-image" class="replace-image" for="image-upload" data-testid="replace-image" hidden>Upload another image</label>
          </div>
        </div>
        <div id="viewer" class="viewer">
          <img id="measurement-image" alt="Uploaded image with detected object mask and distance grid">
          <div class="empty-state">
            <label id="image-dropzone" class="upload-zone" for="image-upload" data-testid="image-dropzone">
              <span>
                <strong>Upload an image</strong>
                <small>Click to choose or drag and drop a JPG, PNG, WEBP, or BMP file</small>
              </span>
            </label>
          </div>
          <input id="image-upload" data-testid="image-upload" type="file" accept="image/jpeg,image/png,image/webp,image/bmp">
        </div>
        <div id="image-note" class="image-note">No image selected.</div>
      </article>

      <aside class="controls">
        <section class="card control-card">
          <h2>Object distance</h2>
          <p>Enter the camera-to-object distance. The mask is reused while the physical measurements update.</p>
          <div class="distance-readout">
            <input id="distance-input" data-testid="measurement-distance-input" type="number" min="0.01" max="10" step="0.01" value="1" aria-label="Object distance in metres">
            <span>metres</span>
          </div>
          <input id="distance-range" data-testid="measurement-distance-range" type="range" min="0.01" max="10" step="0.01" value="1" aria-label="Object distance">
          <div class="range-labels"><span>1 cm</span><span>10 m</span></div>
        </section>

        <section class="card measurements" aria-live="polite">
          <h2>Size measurements</h2>
          <div class="object-name">
            <small>Main object</small>
            <strong id="object-name">No image</strong>
          </div>
          <div class="metric-grid">
            <div class="metric">
              <small>Width</small>
              <strong id="width-value">—</strong>
              <span id="width-secondary">—</span>
            </div>
            <div class="metric">
              <small>Height</small>
              <strong id="height-value">—</strong>
              <span id="height-secondary">—</span>
            </div>
            <div class="metric">
              <small>Visible area</small>
              <strong id="area-value">—</strong>
              <span id="area-secondary">—</span>
            </div>
            <div class="metric">
              <small>Distance</small>
              <strong id="distance-value">1.00 m</strong>
              <span id="distance-secondary">100 cm</span>
            </div>
          </div>
          <div id="measurement-message" class="message" role="alert"></div>
        </section>
      </aside>
    </section>
  </main>

  <script>
    const element = (id) => document.getElementById(id);
    const upload = element('image-upload');
    const replaceImage = element('replace-image');
    const dropzone = element('image-dropzone');
    const viewer = element('viewer');
    const image = element('measurement-image');
    const note = element('image-note');
    const distanceInput = element('distance-input');
    const distanceRange = element('distance-range');
    const statusBox = element('system-status');
    const statusText = element('system-status-text');
    const message = element('measurement-message');

    let selectedFile = null;
    let uploadedImageId = null;
    let previewUrl = null;
    let cellSizeMm = 12;
    let modelReady = false;
    let remeasureTimer = null;
    let requestNumber = 0;

    function distanceMetres() {
      const value = Number(distanceInput.value);
      return Number.isFinite(value) ? Math.min(10, Math.max(0.01, value)) : 1;
    }

    function setStatus(text, state = '') {
      statusText.textContent = text;
      statusBox.className = `status ${state}`.trim();
    }

    function setMessage(text = '') {
      message.textContent = text;
      message.classList.toggle('visible', Boolean(text));
    }

    function showDistance(distance) {
      element('distance-value').textContent = `${distance.toFixed(2)} m`;
      element('distance-secondary').textContent = `${(distance * 100).toFixed(distance < 0.1 ? 1 : 0)} cm`;
    }

    function resetMeasurements(objectText = 'No image') {
      element('object-name').textContent = objectText;
      element('width-value').textContent = '—';
      element('width-secondary').textContent = '—';
      element('height-value').textContent = '—';
      element('height-secondary').textContent = '—';
      element('area-value').textContent = '—';
      element('area-secondary').textContent = '—';
      showDistance(distanceMetres());
    }

    function formatLength(millimetres) {
      const mm = Number(millimetres);
      if (!Number.isFinite(mm)) return ['—', '—'];
      return [`${mm.toFixed(1)} mm`, `${(mm / 10).toFixed(2)} cm`];
    }

    function renderResult(result) {
      viewer.classList.remove('loading');
      if (result.annotated_url) {
        image.src = `${result.annotated_url}?v=${Date.now()}`;
        viewer.classList.add('has-image');
      }
      uploadedImageId = result.image_id || uploadedImageId;
      showDistance(Number(result.distance_m || distanceMetres()));

      if (!result.detected || !result.is_valid) {
        resetMeasurements('Object not detected');
        note.textContent = result.filename || selectedFile?.name || 'Uploaded image';
        setMessage((result.warnings || []).join(' ') || 'No clear main object was detected in this image.');
        setStatus('No object detected', 'error');
        return;
      }

      const width = formatLength(result.estimated_width_mm);
      const height = formatLength(result.estimated_height_mm);
      const area = Number(result.visible_area_mm2);
      element('object-name').textContent = result.class_name || 'Detected object';
      element('width-value').textContent = width[0];
      element('width-secondary').textContent = width[1];
      element('height-value').textContent = height[0];
      element('height-secondary').textContent = height[1];
      element('area-value').textContent = Number.isFinite(area) ? `${area.toFixed(0)} mm²` : '—';
      element('area-secondary').textContent = Number.isFinite(area) ? `${(area / 100).toFixed(2)} cm²` : '—';
      const maskPercent = Number(result.mask_fraction) * 100;
      const maskText = Number.isFinite(maskPercent) ? `Mask covers ${maskPercent.toFixed(1)}% of the image` : 'Mask generated';
      note.textContent = `${result.filename || selectedFile?.name || 'Uploaded image'} · ${maskText}`;
      setMessage('');
      setStatus('Measurement ready', 'ready');
    }

    async function readJson(response) {
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(payload.error || `Request failed (${response.status})`);
      return payload;
    }

    async function analyzeSelectedImage() {
      if (!selectedFile || !modelReady) return;
      const currentRequest = ++requestNumber;
      viewer.classList.add('loading');
      setMessage('');
      setStatus('Detecting object');
      const query = new URLSearchParams({
        distance_m: String(distanceMetres()),
        cell_size_mm: String(cellSizeMm),
      });
      try {
        const response = await fetch(`/api/measurement/upload?${query}`, {
          method: 'POST',
          headers: {
            'Content-Type': selectedFile.type || 'application/octet-stream',
            'X-Filename': encodeURIComponent(selectedFile.name),
          },
          body: selectedFile,
        });
        const result = await readJson(response);
        if (currentRequest === requestNumber) renderResult(result);
      } catch (error) {
        if (currentRequest !== requestNumber) return;
        viewer.classList.remove('loading');
        setMessage(error.message);
        setStatus('Measurement failed', 'error');
      }
    }

    async function remeasure() {
      showDistance(distanceMetres());
      if (!uploadedImageId) return;
      const currentRequest = ++requestNumber;
      setStatus('Updating measurement');
      try {
        const response = await fetch('/api/measurement/remeasure', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            image_id: uploadedImageId,
            distance_m: distanceMetres(),
            cell_size_mm: cellSizeMm,
          }),
        });
        const result = await readJson(response);
        if (currentRequest === requestNumber) renderResult(result);
      } catch (error) {
        if (currentRequest !== requestNumber) return;
        setMessage(error.message);
        setStatus('Measurement failed', 'error');
      }
    }

    function scheduleRemeasure() {
      clearTimeout(remeasureTimer);
      remeasureTimer = setTimeout(remeasure, 180);
    }

    function useFile(file) {
      if (!file) return;
      if (!file.type.startsWith('image/')) {
        setMessage('Choose a supported image file.');
        return;
      }
      selectedFile = file;
      uploadedImageId = null;
      requestNumber += 1;
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = URL.createObjectURL(file);
      image.src = previewUrl;
      viewer.classList.add('has-image');
      replaceImage.hidden = false;
      note.textContent = `${file.name} · waiting for object detection`;
      resetMeasurements('Detecting object');
      setMessage('');
      if (modelReady) analyzeSelectedImage();
    }

    dropzone.addEventListener('click', () => { upload.value = ''; });
    replaceImage.addEventListener('click', () => { upload.value = ''; });
    upload.addEventListener('change', () => useFile(upload.files[0]));
    ['dragenter', 'dragover'].forEach((eventName) => dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.add('dragging');
    }));
    ['dragleave', 'drop'].forEach((eventName) => dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.remove('dragging');
    }));
    dropzone.addEventListener('drop', (event) => useFile(event.dataTransfer.files[0]));

    distanceRange.addEventListener('input', () => {
      distanceInput.value = distanceRange.value;
      showDistance(distanceMetres());
      scheduleRemeasure();
    });
    distanceInput.addEventListener('input', () => {
      const value = Number(distanceInput.value);
      if (Number.isFinite(value)) distanceRange.value = String(Math.min(10, Math.max(0.01, value)));
      showDistance(distanceMetres());
      scheduleRemeasure();
    });
    distanceInput.addEventListener('change', () => {
      const value = distanceMetres();
      distanceInput.value = value.toFixed(value < 0.1 ? 2 : 1);
      distanceRange.value = String(value);
      scheduleRemeasure();
    });

    async function configure() {
      try {
        const config = await readJson(await fetch('/api/measurement/config'));
        cellSizeMm = Number(config.default_cell_size_mm) || 12;
        modelReady = Boolean(config.ready);
        if (!modelReady) throw new Error((config.missing || []).join(' ') || 'Measurement model is unavailable.');
        setStatus('Model ready', 'ready');
        if (selectedFile) analyzeSelectedImage();
      } catch (error) {
        modelReady = false;
        setMessage(error.message);
        setStatus('Model unavailable', 'error');
      }
    }

    resetMeasurements();
    configure();
  </script>
</body>
</html>
"""
