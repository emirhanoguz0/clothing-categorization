"""EXP-018 photo picker and result-link renderer; no model imports."""
from __future__ import annotations

import json

from .live_view import LIVE_CSS, MODE_SCRIPT, camera_panel, live_script
from .queue_view import queue_script
from .webcam_view import PROFILE_CONTROL, WEBCAM_CSS, WEBCAM_SECTION, webcam_script

def unlock_html() -> str:
    """Anonymous page contains no capability, session secret, or private data."""
    return '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clothing Categorization sign in</title>
<style>*{box-sizing:border-box}body{max-width:600px;margin:auto;padding:24px;font:16px/1.5 system-ui,sans-serif}
input,button{font:inherit;max-width:100%}input{display:block;width:100%;margin:8px 0}button{padding:8px 12px}</style></head><body>
<h1>Local sign in</h1><p>Enter the code shown in the terminal where you started the server. Do not share the code.</p>
<form id="unlock"><label for="code">Sign-in code</label><input id="code" type="password" autocomplete="off" required>
<button type="submit">Sign in</button></form><p id="message" role="status"></p>
<script>'use strict';document.getElementById('unlock').addEventListener('submit',async e=>{e.preventDefault();
const input=document.getElementById('code'),code=input.value;input.value='';
try{const r=await fetch('/unlock',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({code}),credentials:'same-origin',redirect:'error',cache:'no-store'});
if(r.ok)location.replace('/');else document.getElementById('message').textContent='The code could not be verified.'}
catch(_){document.getElementById('message').textContent='Could not sign in.'}});</script></body></html>'''

EXPERIMENTAL_SUBTYPE_NOTICE = ('<p class="notice" role="note"><b>EXPERIMENTAL subtype on (E16).</b> '
    'The v10b EfficientNet-B0 subtype result and its B06 calibrated confidence are shown separately for each garment. '
    'This confidence does not verify that the garment exists or that it is not out-of-distribution (OOD); '
    'for an uncertain or unavailable result the parent class is shown.</p>')
C08_SUBTYPE_NOTICE = ('<p class="notice" role="note"><b>EXPERIMENTAL subtype on (C08).</b> '
    'The DINOv2 four-model ensemble shows the 18-code type and its calibrated confidence separately for each garment. '
    'This confidence does not verify that the garment exists or that it is not out-of-distribution (OOD); '
    'for an uncertain result the parent class is shown.</p>')


def launcher_html(token: str, pipeline: str = 'three-model', *, experimental_subtype: bool = False,
                  experimental_webcam: bool = False, experimental_profiles: bool = False,
                  synthetic_live: bool = False, physical_webcam: bool = False,
                  live_profiles: dict | None = None) -> str:
    token_js = json.dumps(token)
    page = r'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clothing Categorization — Photo Analysis</title>
<style>
:root{color-scheme:dark;font:16px/1.55 system-ui,Segoe UI,sans-serif;background:#101512;color:#eef4ef;
  --surface:#19231e;--inset:#111a15;--border:#37483e;--muted:#b5c4bb;--accent:#b8efd0}
*{box-sizing:border-box}[hidden]{display:none!important}
body{max-width:1192px;margin:auto;padding:28px 24px 40px}
.masthead{display:flex;align-items:center;justify-content:space-between;gap:12px;
  border-bottom:1px solid var(--border);padding-bottom:18px}
.brand{font-weight:750;letter-spacing:-.025em}.local{font-size:.875rem;color:var(--accent)}
.intro{margin:clamp(24px,5vw,55px) 0 24px}
h1,h2,p{margin:0}h1{font-size:clamp(2.25rem,5vw,4rem);line-height:1.06;letter-spacing:-.055em}
h2{font-size:1.25rem;letter-spacing:-.02em}p{color:var(--muted)}
.intro p{margin-top:12px;max-width:64ch}
.photo-workspace{display:grid;grid-template-columns:minmax(0,4fr) minmax(0,5fr);gap:18px;align-items:start}
section{min-width:0;padding:22px;border:1px solid var(--border);background:var(--surface);border-radius:18px}
.photo-card>p,.status{margin-top:6px}
.picker{position:relative;display:grid;justify-items:center;gap:10px;margin-top:18px;padding:22px 12px;
  border:1px dashed #60786a;background:var(--inset);border-radius:13px;text-align:center}
.picker-icon{display:grid;place-items:center;font-size:1.45rem;line-height:1;width:40px;height:40px;
  border:1px solid #587866;border-radius:12px;color:var(--accent)}
.picker input{position:absolute;width:1px;height:1px;padding:0;margin:0;clip-path:inset(50%);overflow:hidden}
button,.link,.picker label{display:inline-flex;align-items:center;justify-content:center;min-height:44px;
  max-width:100%;padding:8px 14px;border:1px solid #587866;border-radius:9px;
  background:#20372b;color:#f0faf3;font:inherit;font-weight:650;text-decoration:none;text-align:center;cursor:pointer}
button:hover:not(:disabled),.link:hover,.picker label:hover{background:#304d3d}
button:disabled,.picker input:disabled+label{opacity:.55;cursor:not-allowed}
:focus-visible,.picker input:focus-visible+label{outline:2px solid var(--accent);outline-offset:3px}
.photo-actions{display:grid;gap:8px;margin-top:14px}
#run{background:var(--accent);border-color:var(--accent);color:#14281d}
#run:hover:not(:disabled){background:#d3f8e2}
.file-rules,.privacy,#log,.queue-size,.status{font-size:.875rem}
.photo-card>.privacy{margin-top:14px}
.status{color:var(--accent);font-weight:650;overflow-wrap:anywhere}
#log{margin-top:10px;overflow-wrap:anywhere}
#queue{padding:0;list-style:none;margin:14px 0 0;display:grid;gap:9px}
.queue-empty{display:grid;place-items:center;min-height:112px;margin-top:14px;padding:12px;
  text-align:center;border:1px dashed var(--border);border-radius:11px;background:var(--inset)}
.queue-row{min-width:0;display:grid;grid-template-columns:46px minmax(0,1fr) auto;gap:10px;
  align-items:center;padding:10px;background:var(--inset);border:1px solid var(--border);border-radius:11px}
.queue-thumb{width:46px;height:46px;border-radius:7px;overflow:hidden;background:#27372e}
.queue-thumb img{display:block;width:100%;height:100%;object-fit:cover}
.queue-name{display:block;font-size:.9375rem;line-height:1.3;overflow-wrap:anywhere}
.queue-size{color:var(--muted)}
.queue-badge{justify-self:start;display:inline-flex;align-items:center;gap:6px;
  padding:4px 8px;border-radius:7px;font-size:.75rem;font-weight:700;background:#293a31;color:#d1e5d9}
.queue-badge::before{content:"";width:6px;height:6px;flex:none;border-radius:50%;background:currentColor}
[data-status="uploading"] .queue-badge{background:#24394c;color:#c6e1ff}
[data-status="running"] .queue-badge{background:#443921;color:#ffe1a4}
[data-status="done"] .queue-badge{background:#244538;color:#c5f6d9}
[data-status="failed"] .queue-badge,[data-status="paused"] .queue-badge{background:#482e31;color:#ffd1d3}
.queue-problem,.queue-detail,.queue-row .link{grid-column:2/-1;overflow-wrap:anywhere}
.queue-problem{font-size:.875rem;color:#ffd1d3}
.queue-detail{margin:0;padding:0;font-size:.875rem}
.queue-detail>p{margin-top:6px}.queue-row .link{justify-self:start;font-size:.875rem}
#links .link{margin:8px 8px 0 0}
#webcam-panel{margin-top:18px}
.mode-select{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}
.mode-select [aria-pressed="true"]{background:var(--accent);border-color:var(--accent);color:#14281d}
.mode-select [aria-pressed="true"]:hover{background:#d3f8e2}
.support{margin-top:20px;font-size:.875rem}
.support details{margin-top:9px}.support details p{margin-top:8px}
summary{width:fit-content;max-width:100%;color:var(--accent);cursor:pointer}
pre{white-space:pre-wrap;overflow-wrap:anywhere;max-width:100%}
.notice{border-left:2px solid #ad9562;padding-left:12px;margin:14px 0}
@media(max-width:760px){body{padding:16px 14px 30px}.photo-workspace{grid-template-columns:minmax(0,1fr);gap:12px}
  section{padding:16px}.queue-row{grid-template-columns:42px minmax(0,1fr);row-gap:6px}
  .queue-thumb{width:42px;height:42px;grid-row:span 2}.queue-badge{grid-column:2}
  .queue-detail summary{display:list-item;min-height:44px;align-content:center}
  .queue-row .link{justify-self:stretch}}
</style></head><body>
<header class="masthead"><span class="brand">Clothing Categorization</span><span class="local">Local session</span></header>
<main>
<div class="mode-select" role="group" aria-label="Analysis mode">
<button type="button" id="mode-photo" aria-controls="photo-mode-panel" aria-pressed="true">Photo</button>
<button type="button" id="mode-live" aria-controls="live-mode-panel" aria-pressed="false">Live Camera</button>
</div>
<div id="photo-mode-panel">
<div class="intro"><h1>Photo analysis</h1>
<p>Inspect the garments in your photos and their predicted attributes.</p></div>
__SUBTYPE_NOTICE__
<div class="photo-workspace">
<section class="photo-card" aria-labelledby="upload-title">
<h2 id="upload-title">Upload photos</h2>
<p>Select one or more photos.</p>
<div class="picker"><span class="picker-icon" aria-hidden="true">+</span>
<input type="file" id="photo" multiple accept="image/jpeg,image/png,.jpg,.jpeg,.png" aria-describedby="file-rules">
<label for="photo" id="photo-label">Select photos</label>
<p class="file-rules" id="file-rules">JPG or PNG · At most 30 MiB per photo</p></div>
<div class="photo-actions"><button type="button" id="run" disabled>Start analysis</button>
<button type="button" id="resume" hidden>Check status again</button></div>
<p class="privacy">Photos are processed and stored only on this computer.</p></section>
<section class="photo-card" aria-labelledby="queue-title">
<h2 id="queue-title">Analysis queue</h2>
<div class="status" id="state" role="status">Ready</div>
<p class="queue-empty" id="queue-empty">The photos you select will appear here.</p>
<ol id="queue" role="list" aria-label="Photo queue" hidden></ol>
<p id="log" hidden></p><div id="links"></div></section>
</div>
</div>
<div id="live-mode-panel" hidden>
__WEBCAM_SECTION__
</div>
<aside class="support">
<details><summary>Local setup and troubleshooting</summary>
<p>RF-DETR separates the garments. EfficientNet-B0 scores 19 attributes and DINOv2 ViT-S/14 scores 30.</p>
<p>The model weights and a trusted local DINOv2 source must be prepared beforehand.
The CPU/CUDA choice is made when the server starts; there is no silent device switch and no automatic download.
There is no guarantee it fits in GPU memory on an RTX 3060 Laptop 6 GB; CPU also needs enough RAM.</p>
<p>You can share the error code; do not share the photo, the session key or private local paths.
</p>
<p>There is no calibrated decision threshold for the DINOv2 scores.
The EfficientNet thresholds were set with weak labels.</p></details>
<p class="notice">Results are model predictions.</p>
</aside></main>
<script>
const TOKEN=__TOKEN__;
__QUEUE_SCRIPT__
__CAMERA_SCRIPT__
</script></body></html>'''.replace("__QUEUE_SCRIPT__", queue_script()).replace("__TOKEN__", token_js).replace(
        "__SUBTYPE_NOTICE__", (C08_SUBTYPE_NOTICE if experimental_subtype == 'c08' else EXPERIMENTAL_SUBTYPE_NOTICE)
        if experimental_subtype and pipeline == 'three-model' else ''
        )
    continuous_live = synthetic_live or physical_webcam
    camera = camera_panel(live_profiles, continuous=continuous_live, physical=physical_webcam)
    script = ''
    if continuous_live:
        page = page.replace('</style>', LIVE_CSS + '\n</style>', 1)
        script = webcam_script(continuous=True, physical=physical_webcam) + live_script()
    elif experimental_webcam:
        page = page.replace('</style>', WEBCAM_CSS + '\n</style>', 1)
        camera = WEBCAM_SECTION
        script = webcam_script()
        if experimental_profiles:
            # E11: only when the opt-in persistent worker is running on this server.
            camera = camera.replace('<button type="button" id="track-start"',
                                    PROFILE_CONTROL + '<button type="button" id="track-start"', 1)
    page = page.replace("__WEBCAM_SECTION__", camera).replace("__CAMERA_SCRIPT__", script + MODE_SCRIPT)
    if pipeline == 'yolo':
        page = page.replace('Inspect the garments in your photos and their predicted attributes.',
                            'Only segmentation is performed with YOLO26s. Subtype and attribute analysis are unavailable in this mode.')
        page = page.replace('<p>RF-DETR separates the garments. EfficientNet-B0 scores 19 attributes and DINOv2 ViT-S/14 scores 30.</p>\n', '')
        page = page.replace('The model weights and a trusted local DINOv2 source must be prepared beforehand.',
                            'The local YOLO26s 8-class weights must be verified with SHA256.')
        page = page.replace('There is no calibrated decision threshold for the DINOv2 scores.\nThe EfficientNet thresholds were set with weak labels.',
                            'The YOLO combined upper-clothing class does not distinguish the t-shirt, sweatshirt or hoodie subtypes.')
    return page
