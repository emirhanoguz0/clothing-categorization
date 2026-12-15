"""Local live-mode markup, preview, and result rendering."""
from html import escape

from .errors import error_info


MODE_SCRIPT = r'''
const photoMode=document.getElementById('mode-photo'), liveMode=document.getElementById('mode-live');
if(photoMode&&liveMode){
  const photoPanel=document.getElementById('photo-mode-panel'), livePanel=document.getElementById('live-mode-panel');
  function selectMode(live){
    if(!live&&typeof camShutdown==='function'&&(camStream||camOpening))
      camShutdown('The camera was turned off because you switched to Photo mode.');
    photoPanel.hidden=live;livePanel.hidden=!live;
    document.title=live?'Clothing Categorization — Live Camera':'Clothing Categorization — Photo Analysis';
    photoMode.setAttribute('aria-pressed',String(!live));liveMode.setAttribute('aria-pressed',String(live));
  }
  photoMode.addEventListener('click',()=>selectMode(false));
  liveMode.addEventListener('click',()=>selectMode(true));
}
'''

LIVE_CSS = '''
.live-controls{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}
.live-profile{display:grid;gap:8px;max-width:52ch;margin-top:14px}
.live-profile select{min-height:44px;max-width:100%;padding:8px;color:inherit;font:inherit;
  border:1px solid #587866;border-radius:9px;background:var(--inset)}
.live-profile fieldset{display:grid;gap:6px;border:1px solid var(--line,#3a4a42);border-radius:8px;padding:8px 12px}
.live-profile fieldset label{display:flex;gap:8px;align-items:center;min-height:32px}
.live-profile ul{margin:0;padding-inline-start:20px;color:var(--muted);font-size:.875rem;overflow-wrap:anywhere}
.live-grid{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:14px;margin-top:12px}
.live-feed{position:relative;align-self:start;background:var(--inset);overflow:hidden;border-radius:10px}
#webcam-video{display:block;width:100%;height:auto}
#webcam-video.unmirror{transform:scaleX(-1)}
#live-overlay{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
#live-stats{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:4px 12px;margin:0;color:var(--muted)}
#live-stats dt{font-weight:650}#live-stats dd{margin:0}
#live-results{display:grid;gap:8px;margin-top:12px;overflow-wrap:anywhere}
.live-garment{padding:10px;border:1px solid var(--border);border-radius:9px;background:var(--inset)}
.live-garment h3{font-size:1rem;margin:0 0 4px}.live-garment p{font-size:.875rem;margin:2px 0}
@media(max-width:760px){.live-grid{grid-template-columns:minmax(0,1fr)}}
'''

LIVE_INTRO = '''<div class="intro"><h1>Live camera analysis</h1>
<p>Real camera access is waiting for PHOTO-STABLE #110 approval.</p></div>'''

LIVE_PANEL = '''
<section aria-labelledby="live-title">
<h2 id="live-title">__TITLE__</h2>
<p>__SOURCE_NOTE__</p>
<div class="live-controls">
<button type="button" id="webcam-open">__OPEN__</button>
<button type="button" id="webcam-close" disabled>__CLOSE__</button>
</div>
<p id="webcam-state" role="status">__CLOSED__</p>
<div class="live-profile">
<fieldset id="live-models" role="radiogroup" aria-describedby="live-profile-note"><legend>Model to run (single choice)</legend>
__MODEL_BOXES__
</fieldset>
<select id="track-profile" hidden aria-hidden="true" tabindex="-1">__OPTIONS__</select>
<p id="live-profile-note">RF-DETR (garment detection) always runs; pick a single model from the list to run alongside it.</p>
__PROFILE_PROBLEMS__
</div>
<div class="live-controls">
<button type="button" id="track-start" disabled>Start analysis</button>
<button type="button" id="track-stop" disabled>Stop analysis</button>
</div>
<p id="track-state" role="status">Analysis is off.</p>
<div class="live-grid">
<div class="live-feed" id="live-surface" hidden>
<video id="webcam-video" muted playsinline hidden aria-label="Live preview"></video>
<canvas id="live-overlay" hidden aria-hidden="true"></canvas>
<canvas id="webcam-still" hidden></canvas>
</div>
<div>
<dl id="live-stats" aria-label="Live analysis measurements">
<dt>Preview</dt><dd id="live-preview-fps">—</dd>
<dt>Warmed-up analysis rate</dt><dd id="live-analysis-fps">—</dd>
<dt>Measured profile</dt><dd id="live-frame-profile">—</dd>
<dt>Frames processed</dt><dd id="live-frames">0</dd>
<dt>Last frame time</dt><dd id="live-analysis-time">—</dd>
<dt>Frame → result</dt><dd id="live-result-age">—</dd>
<dt>First result</dt><dd id="live-first-result">—</dd>
<dt id="live-gpu-title" hidden>CUDA peak allocation</dt><dd id="live-gpu" hidden></dd>
</dl>
<p id="live-freshness" role="status" hidden></p>
<div id="live-results"></div>
</div></div>
</section>'''


def camera_panel(profiles: dict | None, *, continuous: bool, physical: bool) -> str:
    if not continuous:
        return LIVE_INTRO + '''<section aria-labelledby="live-title">
<h2 id="live-title">Camera unavailable</h2>
<p>A physical camera cannot be opened in this session. Use Photo mode to run an analysis.</p></section>'''
    from .profiles import PROFILES
    options = []
    problems = []
    profiles = profiles or {}
    ok = {name: name in profiles and profiles[name] is None for name in PROFILES}
    available = any(ok.values())
    # Hidden select keeps the existing profile protocol; the single-choice model list below sets its value.
    preferred = 'fast_subtype' if ok.get('fast_subtype') else 'fast'
    for name, profile in PROFILES.items():
        state = (' selected' if name == preferred else '') if ok[name] else ' disabled'
        options.append(f'<option value="{name}"{state}>{profile["label_tr"]}</option>')
    boxes = []
    for profile, title in (('fast', 'None · RF-DETR only'), ('balanced', 'EfficientNet · 19 attributes'),
                           ('detailed', 'DINOv2 · 30 attributes (with the EfficientNet intermediate output)'),
                           ('fast_subtype', 'DINOv2 C08 · garment type (18 classes)')):
        usable = ok.get(profile)
        attrs = (' checked' if profile == preferred else '') if usable else ' disabled'
        boxes.append(f'<label><input type="radio" name="live-model" value="{profile}"{attrs}> {title}'
                     f'{"" if usable else " · Unavailable"}</label>')
        code = profiles.get(profile)
        if not usable and isinstance(code, str):
            problem = error_info(code)
            problems.append(f'<li>{title} · {escape(problem["message"])} ({escape(problem["code"])})</li>')
    if not available and not problems:
        problems.append('<li>No analysis profile is available in this session.</li>')
    labels = {
        '__TITLE__': 'Camera' if physical else 'Synthetic camera',
        '__SOURCE_NOTE__': ('Camera permission is requested only when you turn it on. Frames are processed in sequence for local analysis.'
                            if physical else 'Animated drawings produce a local video stream. While analysis is on, frames are processed in sequence.'),
        '__OPEN__': 'Turn camera on' if physical else 'Turn synthetic camera on',
        '__CLOSE__': 'Turn camera off' if physical else 'Turn synthetic camera off',
        '__CLOSED__': 'Camera is off.' if physical else 'Synthetic camera is off.',
        '__OPTIONS__': ''.join(options),
        '__MODEL_BOXES__': ''.join(boxes),
        '__PROFILE_PROBLEMS__': '<ul>' + ''.join(problems) + '</ul>' if problems else '',
    }
    panel = LIVE_PANEL
    for marker, value in labels.items():
        panel = panel.replace(marker, value)
    intro = ('<div class="intro"><h1>Live camera analysis</h1></div>' if physical else LIVE_INTRO)
    return intro + panel


def live_script() -> str:
    """Hooks for the common E09 preview lifecycle and E10 sequential job loop."""
    return r'''
const liveOverlay=document.getElementById('live-overlay'), liveResults=document.getElementById('live-results');
const livePreviewFps=document.getElementById('live-preview-fps'), liveAnalysisFps=document.getElementById('live-analysis-fps');
const liveFrameProfile=document.getElementById('live-frame-profile');
const liveFrames=document.getElementById('live-frames'), liveAnalysisTime=document.getElementById('live-analysis-time');
const liveResultAge=document.getElementById('live-result-age'), liveGpu=document.getElementById('live-gpu');
const liveFreshness=document.getElementById('live-freshness');
const liveFirstResult=document.getElementById('live-first-result');
const liveGpuTitle=document.getElementById('live-gpu-title');
const LIVE_MAX_AGE_MS=2500;
const liveMaskCanvas=document.createElement('canvas');
let sourceAnimation=null, previewCallback=null, previewNative=false, overlayExpiry=null, firstResultAt=null;
const liveNumber=value=>new Intl.NumberFormat('en-US',{maximumFractionDigits:2}).format(value);
const hasNumber=value=>typeof value==='number'&&Number.isFinite(value);

function createSyntheticStream(){
  const canvas=document.createElement('canvas');
  canvas.width=960;canvas.height=540;
  const context=canvas.getContext('2d');
  if(!context||typeof canvas.captureStream!=='function')throw new Error('Canvas stream unavailable');
  function garment(points,x,y,color){
    context.beginPath();context.moveTo(x+points[0][0],y+points[0][1]);
    for(const [px,py] of points.slice(1))context.lineTo(x+px,y+py);
    context.closePath();context.fillStyle=color;context.fill();
    context.strokeStyle='#172f40';context.lineWidth=4;context.stroke();
  }
  const shirt=[[-65,24],[-30,0],[-13,0],[-8,11],[0,15],[8,11],[13,0],[30,0],[65,24],
    [52,52],[34,43],[34,122],[-34,122],[-34,43],[-52,52]];
  const pants=[[-39,0],[39,0],[51,142],[13,142],[0,57],[-13,142],[-51,142]];
  const dress=[[-25,0],[-10,0],[0,16],[10,0],[25,0],[46,34],[31,49],[20,38],[18,66],
    [63,146],[-63,146],[-18,66],[-20,38],[-31,49],[-46,34]];
  function paint(now){
    const t=now/1000;
    context.fillStyle='#202d36';context.fillRect(0,0,960,540);
    context.fillStyle='#32464e';context.fillRect(0,370,960,170);
    context.fillStyle='#638079';context.fillRect(95,110,770,5);
    garment(shirt,240+50*Math.sin(t*.75),152+14*Math.cos(t),'#e3b971');
    garment(pants,480+46*Math.sin(t*.63+2),210+12*Math.cos(t*.85),'#88b9d7');
    garment(dress,720+51*Math.sin(t*.67+4),152+14*Math.sin(t),'#d797a2');
  }
  paint(performance.now());
  const stream=canvas.captureStream(30);
  function animate(now){paint(now);sourceAnimation=requestAnimationFrame(animate)}
  sourceAnimation=requestAnimationFrame(animate);
  return stream;
}

function livePreviewStarted(){
  const stream=camStream;
  previewNative=typeof camVideo.requestVideoFrameCallback==='function';
  const hasQuality=typeof camVideo.getVideoPlaybackQuality==='function';
  if(!previewNative&&!hasQuality)return;
  let sampleAt=null,sampleFrames=0;
  const schedule=callback=>previewNative?camVideo.requestVideoFrameCallback(callback):requestAnimationFrame(callback);
  function measure(now,metadata){
    if(camStream!==stream)return;
    const quality=previewNative?null:camVideo.getVideoPlaybackQuality();
    const frames=previewNative?metadata.presentedFrames:quality.totalVideoFrames-quality.droppedVideoFrames;
    if(sampleAt===null){sampleAt=now;sampleFrames=frames}
    else if(now-sampleAt>=1000){
      livePreviewFps.textContent=liveNumber((frames-sampleFrames)*1000/(now-sampleAt))+' FPS';
      sampleAt=now;sampleFrames=frames;
    }
    previewCallback=schedule(measure);
  }
  previewCallback=schedule(measure);
}

function liveShutdown(wasTracking){
  if(sourceAnimation!==null){cancelAnimationFrame(sourceAnimation);sourceAnimation=null}
  if(previewCallback!==null){
    if(previewNative)camVideo.cancelVideoFrameCallback?.(previewCallback);
    else cancelAnimationFrame(previewCallback);
    previewCallback=null;
  }
  livePreviewFps.textContent='—';
  liveClear();
  if(wasTracking)trackState.textContent='Analysis stopped.';
}

function liveHideOverlay(){
  if(overlayExpiry!==null){clearTimeout(overlayExpiry);overlayExpiry=null}
  const context=liveOverlay.getContext('2d');
  if(context)context.clearRect(0,0,liveOverlay.width,liveOverlay.height);
  liveOverlay.hidden=true;
}

function liveClear(message=''){
  liveHideOverlay();
  liveFreshness.hidden=true;
  liveResults.textContent=message;
}

function liveAnalysisStarted(){
  liveClear();
  firstResultAt=null;
  liveFirstResult.textContent='—';
  trackState.textContent='Waiting for the first frame. Models are prepared on first use.';
  liveFrames.textContent='0';
  liveAnalysisFps.textContent=liveAnalysisTime.textContent=liveResultAge.textContent=liveFrameProfile.textContent='—';
  liveGpu.hidden=liveGpuTitle.hidden=true;
}

function liveMask(context,mask,box,color){
  if(!mask||!Number.isInteger(mask.width)||!Number.isInteger(mask.height)||
    mask.width<1||mask.height<1||mask.width>256||mask.height>256||typeof mask.bits!=='string')return;
  const pixels=mask.width*mask.height;
  if(mask.bits.length>4*Math.ceil(Math.ceil(pixels/8)/3))return;
  let bits;
  try{bits=atob(mask.bits)}catch(_){return}
  if(bits.length!==Math.ceil(pixels/8))return;
  liveMaskCanvas.width=mask.width;liveMaskCanvas.height=mask.height;
  const maskContext=liveMaskCanvas.getContext('2d');
  if(!maskContext)return;
  const image=maskContext.createImageData(mask.width,mask.height);
  for(let i=0;i<pixels;i++){
    if(bits.charCodeAt(i>>3)&(128>>(i&7))){
      const offset=i*4;
      image.data[offset]=color[0];image.data[offset+1]=color[1];image.data[offset+2]=color[2];image.data[offset+3]=85;
    }
  }
  maskContext.putImageData(image,0,0);
  context.imageSmoothingEnabled=false;
  context.drawImage(liveMaskCanvas,...box);
}

function liveAttributeText(name,rows){
  const scores=Array.isArray(rows)?rows.filter(row=>row&&typeof row.attribute_name==='string'&&hasNumber(row.score)):[];
  return name+' · '+(scores.length?scores.map(row=>row.attribute_name+' '+liveNumber(row.score)).join(', '):'Unavailable');
}

function liveSubtypeText(subtype){
  if(!subtype||typeof subtype!=='object')return null;
  if(subtype.status==='predicted'&&typeof subtype.label_tr==='string')return subtype.label_tr+(hasNumber(subtype.confidence)?' '+liveNumber(subtype.confidence):'');
  if(subtype.status==='unknown')return (typeof subtype.fallback_tr==='string'?subtype.fallback_tr:'Type')+' (not sure)';
  return null;
}

function liveGarment(context,garment,profile){
  const bbox=garment?.bbox_xyxy;
  if(!Array.isArray(bbox)||bbox.length!==4||!bbox.every(hasNumber))return null;
  const [x,y,x2,y2]=bbox, box=[x,y,x2-x,y2-y];
  if(x2<=x||y2<=y)return null;
  const color=garment.ambiguous?[255,210,128]:[160,251,222];
  const lineColor='rgb('+color.join(',')+')';
  const identity=typeof garment.track_id==='string'?garment.track_id+' · ':'';
  const subtypeText=liveSubtypeText(garment.subtype);
  const parentName=garment.parent_tr||garment.parent||'Garment';
  const detScore=hasNumber(garment.score)?liveNumber(garment.score):null;
  const label=identity+(subtypeText||parentName)+(garment.ambiguous?' · Ambiguous match':'');
  // Without a subtype the text stays exactly as before ("Top · 0.98").
  const score=subtypeText?' · detection: '+parentName+(detScore?' '+detScore:''):(detScore?' · '+detScore:'');
  if(context){
    liveMask(context,garment.mask,box,color);
    context.strokeStyle=lineColor;context.lineWidth=3;
    context.setLineDash(garment.ambiguous?[9,5]:[]);
    context.strokeRect(...box);
    context.font='600 19px system-ui';
    const textX=Math.max(0,Math.min(x,liveOverlay.width-110)), textY=Math.max(25,y);
    const textWidth=Math.min(context.measureText(label+score).width+16,liveOverlay.width-textX);
    context.fillStyle='#101512';context.fillRect(textX,textY-25,textWidth,25);
    context.fillStyle=lineColor;context.fillText(label+score,textX+8,textY-7,textWidth-16);
  }
  const card=document.createElement('article'), heading=document.createElement('h3');
  card.className='live-garment';heading.textContent=label+score;card.append(heading);
  if(garment.subtype&&typeof garment.subtype==='object'){
    const sub=document.createElement('p');
    sub.textContent='Subtype (DINOv2 C08) · '+(subtypeText||'Unavailable');
    card.append(sub);
  }
  for(const [name,key] of [['EfficientNet','efficientnet'],['DINOv2','dinov2']]){
    const base=typeof profile==='string'?profile.replace('_subtype',''):profile;
    if(base==='fast'||(base==='balanced'&&key==='dinov2'))continue;
    const details=document.createElement('p');
    details.textContent=liveAttributeText(name,garment.attributes?.[key]);
    card.append(details);
  }
  return card;
}

function liveRender(frame,captured,index){
  if(!frame||!Number.isInteger(frame.width)||!Number.isInteger(frame.height)||
    frame.width<1||frame.height<1||frame.width>960||frame.height>540||!Array.isArray(frame.garments))return false;
  const now=performance.now(), age=now-captured;
  if(firstResultAt===null){
    firstResultAt=now;
    liveFirstResult.textContent=liveNumber(age/1000)+' s';
  }
  const elapsed=now-firstResultAt;
  liveFrames.textContent=String(Number.isInteger(frame.frames_analysed)?frame.frames_analysed:index);
  liveAnalysisFps.textContent=elapsed>0?liveNumber((index-1)*1000/elapsed)+' FPS':'—';
  liveFrameProfile.textContent=Object.hasOwn(PROFILE_TR,frame.profile)?PROFILE_TR[frame.profile]:'—';
  liveAnalysisTime.textContent=hasNumber(frame.analysis_seconds)?liveNumber(frame.analysis_seconds)+' s':'—';
  liveResultAge.textContent=liveNumber(age/1000)+' s';
  const hasGpu=hasNumber(frame.peak_cuda_allocator_mb);
  liveGpu.hidden=liveGpuTitle.hidden=!hasGpu;
  liveGpu.textContent=hasGpu?liveNumber(frame.peak_cuda_allocator_mb)+' MiB':'';
  liveClear();
  function expire(){
    liveHideOverlay();
    liveFreshness.textContent='The latest result timed out for the preview. The cards shown belong to the last completed frame.';
    liveFreshness.hidden=false;
  }
  liveOverlay.width=frame.width;liveOverlay.height=frame.height;
  const [videoWidth,videoHeight]=liveCaptureSize();
  const fresh=age<LIVE_MAX_AGE_MS&&frame.width===videoWidth&&frame.height===videoHeight;
  const context=fresh?liveOverlay.getContext('2d'):null;
  const cards=frame.garments.map(garment=>liveGarment(context,garment,frame.profile)).filter(Boolean);
  if(cards.length){
    liveOverlay.hidden=!fresh;liveResults.replaceChildren(...cards);
  }else{
    liveResults.textContent='No garment detected in this frame.';
  }
  if(index===1)trackState.textContent='Analysis is running.';
  if(fresh)overlayExpiry=setTimeout(expire,Math.max(0,LIVE_MAX_AGE_MS-(performance.now()-captured)));
  else if(age>=LIVE_MAX_AGE_MS)expire();
  else{
    liveFreshness.textContent='The image size changed. The layout will update on the next frame.';
    liveFreshness.hidden=false;
  }
  return true;
}

camVideo.addEventListener('loadeddata',camDraw);
camVideo.addEventListener('resize',()=>{liveHideOverlay();camDraw()});
trackProfile.addEventListener('change',camDraw);

// Model list (single choice) -> existing profile name; RF-DETR always runs.
const liveModels=document.getElementById('live-models');
const liveModelRadios=liveModels?[...liveModels.querySelectorAll('input[name="live-model"]')]:[];
function liveModelProfile(){
  const chosen=liveModelRadios.find(radio=>radio.checked);
  if(!chosen)return;
  trackProfile.value=chosen.value;
  trackProfile.dispatchEvent(new Event('change'));
}
if(liveModelRadios.length){
  for(const radio of liveModelRadios)radio.addEventListener('change',liveModelProfile);
  new MutationObserver(()=>{liveModels.disabled=trackProfile.disabled})
    .observe(trackProfile,{attributes:true,attributeFilter:['disabled']});
  liveModelProfile();
}
'''
