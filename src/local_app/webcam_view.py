"""E09/E10 experimental local webcam prototype; browser-only, default off, no model imports.

The camera never starts by itself. A live preview stays in the page (no
recording, no audio, no periodic upload). Only a user-captured single still is
added to the existing E08 photo queue and sent through the existing
``/api/analyze`` contract after a separate explicit "Analyze" click.

E10 adds an explicit, user-started tracking run: frames are captured and sent
strictly one at a time (next capture only after the previous job finished),
capped at 10 per run, through the same endpoint with a per-run header. The
server returns session-local track IDs in the existing owner-checked status.

Continuous live mode uses the same lifecycle and sequential job loop with a
canvas or opted-in webcam stream and no fixed frame limit.
"""

WEBCAM_CSS = ('#webcam-video,#webcam-still{display:block;max-width:100%;max-height:360px;'
              'margin-top:12px;border-radius:9px;background:#000}'
              '#webcam-video[hidden],#webcam-still[hidden]{display:none}'
              '#webcam-video.unmirror{transform:scaleX(-1)}'
              '#track-table{overflow-x:auto}#track-table table{border-collapse:collapse;width:100%;margin-top:10px}'
              '#track-table th,#track-table td{border-bottom:1px solid #324057;padding:6px 8px;text-align:left;'
              'vertical-align:top;font-size:14px}#track-frames{width:5em}')

# E11 (opt-in, only with --experimental-persistent-worker): profile choice for a tracking run.
PROFILE_CONTROL = '''<label for="track-profile">Run profile (EXPERIMENTAL · E11)</label>
<select id="track-profile">
<option value="fast">Fast — RF-DETR full frame only; EfficientNet and DINOv2 unavailable</option>
<option value="balanced">Balanced — RF-DETR full frame + EfficientNet 19; DINOv2 unavailable</option>
<option value="detailed" selected>Detailed — the same three models as photo analysis (RF-DETR tiled + EfficientNet + DINOv2)</option>
</select>
<p class="notice" role="note">The profile only selects which model stages run; classes, thresholds and model
weights do not change. Skipped stages are shown in the result as <b>unavailable</b>; features are not
copied from earlier frames. Models are loaded once on the first tracking frame (about a minute on CPU) and are released
from memory when the server is idle. Timings are measurements on this computer; they are not a real-time FPS or accuracy claim.</p>
'''

WEBCAM_SECTION = '''<section id="webcam-panel" aria-labelledby="webcam-title">
<h2 id="webcam-title">Camera (EXPERIMENTAL · E09)</h2>
<p class="notice" role="note"><b>Experimental local prototype.</b> The camera never starts by itself; no audio is captured,
no video is recorded and frames are not sent continuously. Only the single frame you take with <b>Capture frame</b> is added to the photo
queue and is sent to the 127.0.0.1 server when you click <b>Analyze</b>. Model quality
on camera images has not been accepted.</p>
<button type="button" id="webcam-open">Turn camera on</button>
<button type="button" id="webcam-capture" disabled>Capture frame</button>
<button type="button" id="webcam-close" disabled>Turn camera off</button>
<button type="button" id="webcam-analyze" disabled>Analyze</button>
<p id="webcam-state" role="status">Camera is off.</p>
<video id="webcam-video" muted playsinline hidden aria-label="Live camera preview (on this page only)"></video>
<canvas id="webcam-still" hidden role="img" aria-label="Last captured frame"></canvas>
<h3 id="track-title">Garment tracking (EXPERIMENTAL · E10)</h3>
<p class="notice" role="note">Tracking starts only with <b>Start tracking</b>. Frames are analyzed <b>one at a time</b>:
no new frame is captured or sent until the previous frame's result arrives; there is no pending queue. At most
10 frames are processed per tracking run; the frames and their results are stored in the local outputs/ folder on this computer. On CPU each frame
can take minutes; this is <b>not real-time tracking</b>. Track IDs (T1, T2…) are temporary
labels that belong only to this tracking run.</p>
<label for="track-frames">Number of frames to analyze (1–10)</label>
<input type="number" id="track-frames" min="1" max="10" value="5">
<button type="button" id="track-start" disabled>Start tracking</button>
<button type="button" id="track-stop" disabled>Stop tracking</button>
<p id="track-state" role="status">Tracking is off.</p>
<div id="track-table" aria-live="polite"></div>
</section>'''


def webcam_script(*, continuous: bool = False, physical: bool = False) -> str:
    """Runs after queue_script(): uses its entries/active/blocked/processQueue/enqueueCapture."""
    source = r'''
const continuousLive=__CONTINUOUS__, physicalCamera=__PHYSICAL__;
const camVideo=document.getElementById('webcam-video'), camStill=document.getElementById('webcam-still');
const camOpen=document.getElementById('webcam-open'), camCapture=document.getElementById('webcam-capture');
const camClose=document.getElementById('webcam-close'), camAnalyze=document.getElementById('webcam-analyze');
const camState=document.getElementById('webcam-state');
const liveSurface=document.getElementById('live-surface');
const CAM_ERRORS={
  NotAllowedError:'Camera permission was denied. You can allow it in the browser permissions or continue by selecting a photo.',
  SecurityError:'Camera permission was denied. You can allow it in the browser permissions or continue by selecting a photo.',
  NotFoundError:'No camera was found. You can continue by selecting a photo.',
  OverconstrainedError:'No suitable camera was found. You can continue by selecting a photo.',
  NotReadableError:'The camera could not be opened; another application may be using it. Close it and try again.',
  AbortError:'The camera could not be opened; another application may be using it. Close it and try again.'};
let camStream=null, camOpening=false, camGen=0, camShots=0;
function camSay(message){camState.textContent=message}
let trackOn=false, trackLoopRunning=false, trackGen=0;
const trackStart=document.getElementById('track-start'), trackStop=document.getElementById('track-stop');
const trackFrames=document.getElementById('track-frames'), trackState=document.getElementById('track-state');
const trackTable=document.getElementById('track-table');
const trackProfile=document.getElementById('track-profile'); // E11: null unless the worker is enabled
const PROFILE_TR={fast:'Fast',balanced:'Balanced',detailed:'Detailed',
  fast_subtype:'Fast + subtype',balanced_subtype:'Balanced + subtype',detailed_subtype:'Detailed + subtype'};
const STAGE_TR=s=>s&&s.status==='run'?'ran':'unavailable (skipped by profile)';
const canRunLive=()=>!!camVideo.videoWidth&&!!camVideo.videoHeight&&
  !!trackProfile.value&&!(trackProfile.selectedOptions?.[0]?.disabled);
function camDraw(){
  const locked=active||blocked;
  camOpen.disabled=!!camStream||camOpening;
  camClose.disabled=!camStream&&!camOpening;
  if(camCapture)camCapture.disabled=!camStream||locked;
  if(camAnalyze)camAnalyze.disabled=locked||!entries.some(e=>e.status==='queued');
  camVideo.hidden=!camStream;
  if(liveSurface)liveSurface.hidden=!camStream;
  trackStart.disabled=!camStream||locked||trackLoopRunning||(continuousLive&&!canRunLive());
  trackStop.disabled=!trackOn;
  if(trackFrames)trackFrames.disabled=trackLoopRunning;
  if(trackProfile)trackProfile.disabled=trackLoopRunning||
    (continuousLive&&Array.from(trackProfile.options).every(option=>option.disabled));
}
function camStopTracks(stream){
  for(const track of stream.getTracks()){try{track.stop()}catch(_){}}
}
function camShutdown(message){
  // Invalidate any pending permission prompt and stop every MediaStreamTrack.
  // E10: closing the camera also ends tracking; an in-flight job only finishes.
  const wasTracking=trackOn;
  trackOn=false;trackGen++;
  camGen++;camOpening=false;
  const stream=camStream;camStream=null;
  if(stream)camStopTracks(stream);
  try{camVideo.pause()}catch(_){}
  camVideo.srcObject=null;
  if(continuousLive)liveShutdown(wasTracking);
  if(message)camSay(message);
  camDraw();
}
async function camStart(){
  if(camStream||camOpening)return;
  // --physical-webcam: real camera only; --synthetic-live (automated tests, no camera): generated video.
  const synthetic=continuousLive&&!physicalCamera;
  const media=navigator.mediaDevices;
  if(!synthetic&&(!window.isSecureContext||typeof media?.getUserMedia!=='function')){
    camSay('The camera is unavailable in this browser or at this address. Use http://127.0.0.1 or continue by selecting a photo.');
    return;
  }
  const gen=++camGen;camOpening=true;
  camSay(synthetic?'Preparing the synthetic preview…':'Waiting for camera permission…');camDraw();
  let stream;
  try{stream=synthetic?createSyntheticStream():await media.getUserMedia({video:true,audio:false})}
  catch(err){
    if(gen===camGen){
      camOpening=false;
      camSay(synthetic?'The synthetic preview could not be opened in this browser.':
        CAM_ERRORS[err&&err.name]||'The camera could not be opened. You can continue by selecting a photo.');
      camDraw();
    }
    return;
  }
  if(gen!==camGen){camStopTracks(stream);return} // closed or page hidden while asking
  camOpening=false;
  for(const track of stream.getTracks()){
    if(track.kind!=='video'){try{track.stop()}catch(_){}continue}
    track.addEventListener('ended',()=>{
      if(camStream===stream)camShutdown('The camera connection was lost; the camera was turned off. You can try turning it on again.');
    });
  }
  // The physical camera arrives mirrored: flip the preview and every captured frame the same way,
  // so analysed frames, boxes and the preview all show the real (non-mirrored) scene.
  camVideo.classList?.toggle('unmirror',!synthetic);
  camStream=stream;camVideo.srcObject=stream;
  camSay(synthetic?'Synthetic preview is on.':
    'Camera is on. Frames are sent to the local server only while analysis is running.');camDraw();
  try{
    await camVideo.play();
    if(continuousLive&&camStream===stream)livePreviewStarted();
  }catch(_){
    if(camStream===stream)camShutdown('The preview could not be played. Try turning the camera on again.');
  }
}
function camGrab(){
  if(!camStream||active||blocked)return;
  const width=camVideo.videoWidth, height=camVideo.videoHeight;
  if(!width||!height){camSay('The image is not ready yet; try again in a moment.');return}
  const context=camStill.getContext('2d');
  if(!context){camSay('The frame could not be captured; try again.');return}
  camStill.width=width;camStill.height=height;camDrawFrame(context,width,height);
  camStill.hidden=false;camCapture.disabled=true;
  camStill.toBlob(blob=>{
    if(!blob||!blob.size||!['image/jpeg','image/png'].includes(blob.type)){
      camSay('The frame could not be captured; try again.');camDraw();return;
    }
    const ext=blob.type==='image/png'?'.png':'.jpg';
    const shot=new File([blob],'camera-frame-'+(++camShots)+ext,{type:blob.type});
    camSay(enqueueCapture(shot)?'Frame added to the queue. Press the "Analyze" button to send it.':
      'The queue is busy; the frame was not added.');
    camDraw();
  },'image/jpeg',0.92);
}
function liveCaptureSize(){
  const width=camVideo.videoWidth, height=camVideo.videoHeight;
  const scale=continuousLive?Math.min(1,960/width,540/height):1;
  return [Math.round(width*scale),Math.round(height*scale)];
}
function camDrawFrame(context,width,height){
  if(!camVideo.classList?.contains('unmirror')){context.drawImage(camVideo,0,0,width,height);return}
  context.save();context.translate(width,0);context.scale(-1,1);
  context.drawImage(camVideo,0,0,width,height);context.restore();
}
function trackBlob(){
  // One still from the live preview; nothing is buffered between frames.
  return new Promise(resolve=>{
    const [width,height]=liveCaptureSize();
    const context=width&&height?camStill.getContext('2d'):null;
    if(!context){resolve(null);return}
    camStill.width=width;camStill.height=height;camDrawFrame(context,width,height);
    if(!continuousLive)camStill.hidden=false;
    camStill.toBlob(blob=>{
      if(continuousLive)camStill.width=0;
      resolve(blob&&blob.size&&blob.type==='image/jpeg'?blob:null);
    },'image/jpeg',0.92);
  });
}
function trackCell(row,text){const cell=document.createElement('td');cell.textContent=text;row.append(cell)}
const SUBTYPE_TR={predicted:'prediction',unknown:'unknown',unavailable:'unavailable',not_applicable:'not applicable'};
function trackRender(snapshot){
  window.__trackSnapshot=snapshot;
  if(!snapshot||!Array.isArray(snapshot.tracks)){trackTable.replaceChildren();return}
  const table=document.createElement('table'), head=document.createElement('tr');
  for(const name of ['Track ID','State','Parent class','Frames seen','Last score','Subtype (per frame)','Warning'])
    {const th=document.createElement('th');th.textContent=name;head.append(th)}
  table.append(head);
  const rows=snapshot.tracks.concat((snapshot.ended_tracks||[]).map(t=>({...t,state_label:'Ended'})));
  for(const t of rows){
    const row=document.createElement('tr');
    trackCell(row,String(t.track_id));trackCell(row,String(t.state_label));
    trackCell(row,String(t.parent_tr)+(t.class_stable?'':' (unstable)'));
    trackCell(row,t.first_frame+'–'+t.last_frame+' · '+t.hits+' frames');
    trackCell(row,typeof t.last_score==='number'?t.last_score.toFixed(2):'—');
    const counts=Object.entries(t.subtype?.status_counts||{}).map(([k,v])=>(SUBTYPE_TR[k]||k)+' '+v).join(', ');
    trackCell(row,(t.subtype?.consistent_predicted_label?t.subtype.consistent_predicted_label+' · ':'')+(counts||'—'));
    const warn=[];
    if(t.ambiguous_matches)warn.push('ambiguous match '+t.ambiguous_matches);
    if(t.class_changes)warn.push('category changed '+t.class_changes);
    if(t.recoveries)warn.push('recovered from loss '+t.recoveries);
    trackCell(row,warn.join(' · ')||'—');table.append(row);
  }
  const m=snapshot.metrics||{}, last=(snapshot.frames||[]).slice(-1)[0];
  const note=document.createElement('p');
  note.textContent='Frame '+snapshot.frames_analysed+'/'+snapshot.max_frames+' · tracks created '+m.tracks_created+
    ' · matched '+m.matched+' · temporary losses '+m.lost_events+' · recovered '+m.recovered+' · ended '+m.ended+
    ' · ambiguous matches '+m.ambiguous_matches+(last&&last.timing&&typeof last.timing.analysis_seconds==='number'?
    ' · last frame server analysis time '+last.timing.analysis_seconds.toFixed(1)+' s':'');
  const parts=[note];
  const plan=last&&last.timing&&last.timing.stage_plan;
  if(plan){
    const p=document.createElement('p');
    p.textContent='Profile: '+(PROFILE_TR[plan.profile]||plan.profile)+' · RF-DETR: '+STAGE_TR(plan.rfdetr)+
      ' · EfficientNet: '+STAGE_TR(plan.efficientnet)+' · DINOv2: '+STAGE_TR(plan.dinov2)+
      (last.timing.worker&&typeof last.timing.worker.worker_total_seconds==='number'?
       ' · model process '+last.timing.worker.worker_total_seconds.toFixed(1)+' s':'');
    parts.push(p);
  }
  trackTable.replaceChildren(...parts,table);
}
function trackHex(){const bytes=new Uint8Array(16);crypto.getRandomValues(bytes);return Array.from(bytes,b=>b.toString(16).padStart(2,'0')).join('')}
async function trackPoll(id){
  let failures=0;const deadline=Date.now()+30*60*1000;
  for(let attempt=0;attempt<720;attempt++){
    if(Date.now()>=deadline)return {code:'POLL_TIMEOUT'};
    let result;
    try{result=await request('/api/status/'+encodeURIComponent(id))}
    catch(err){if(++failures>=3)return {code:'CONNECTION_FAILED'};await wait(1200*failures);continue}
    failures=0;const {response,json}=result;
    if(!response.ok||!['running','done','failed'].includes(json.status))return {code:'STATUS_UNAVAILABLE'};
    if(json.status!=='running')return {json};
    const pollDelay=continuousLive?250+Math.max(0,attempt-5)*125:1500+attempt*250;
    await wait(Math.min(pollDelay,5000));
  }
  return {code:'POLL_TIMEOUT'};
}
async function trackLoop(){
  if(trackLoopRunning||!camStream||active||blocked||(continuousLive&&!canRunLive()))return;
  const total=continuousLive?Infinity:Math.max(1,Math.min(10,Math.floor(Number(trackFrames.value))||1));
  if(trackFrames)trackFrames.value=String(total);
  const runId=trackHex(), timings=[];
  const profile=trackProfile&&PROFILE_TR[trackProfile.value]?trackProfile.value:null;let lastCapture=null, ended='Tracking finished';
  // Lifecycle token: stop/close/pagehide/hidden or a reopened camera invalidates
  // this run, so a late canvas toBlob() can never start an upload afterwards.
  const gen=++trackGen, camRun=camGen, stream=camStream;
  const current=()=>trackOn&&gen===trackGen&&camRun===camGen&&stream===camStream&&!!camStream;
  trackOn=true;trackLoopRunning=true;active=true;draw();
  if(continuousLive)liveAnalysisStarted();
  try{
    for(let index=1;index<=total;index++){
      if(!current()){ended='Tracking stopped';break}
      const frameLabel='Frame '+index+(continuousLive?'':'/'+total);
      if(!continuousLive)trackState.textContent=frameLabel+' capturing…';
      const captureStart=performance.now();
      const blob=await trackBlob();
      if(!current()){ended='Tracking stopped';break} // stopped while encoding: no upload
      if(!blob){ended='Tracking stopped with an error: frame could not be captured';break}
      const captured=continuousLive?captureStart:performance.now();
      const interval=lastCapture===null?null:(captured-lastCapture)/1000;lastCapture=captured;
      if(!continuousLive)
        trackState.textContent=frameLabel+' analyzing (no new frame is sent until the previous one completes)…';
      let result;
      const headers={'Content-Type':'image/jpeg','X-Garment-Track-Run':runId};
      if(profile)headers['X-Garment-Profile']=profile;
      if(continuousLive)headers['X-Garment-Live']='1';
      try{result=await request('/api/analyze',{method:'POST',headers,body:blob})}
      catch(err){ended='Tracking stopped with an error: connection';break}
      if(!result.response.ok||typeof result.json.job_id!=='string'||!/^[a-f0-9]{24}$/.test(result.json.job_id)){
        const safe=problem(result.json&&result.json.error_code);
        ended='Tracking stopped with an error: '+safe.message+(continuousLive?' ('+safe.code+')':'');break;
      }
      const polled=await trackPoll(result.json.job_id);
      if(polled.code){ended='Tracking stopped with an error: status could not be verified ('+polled.code+'). The analysis may still be running; not resent';break}
      const latency=(performance.now()-captured)/1000;
      if(continuousLive){
        if(!current()){ended='Tracking stopped';break}
        if(polled.json.status==='failed'){
          const safe=problem(polled.json.error?.code||polled.json.error_code);
          ended='Tracking stopped with an error: '+safe.message+' ('+safe.code+')';break;
        }
        if(!liveRender(polled.json.live_frame,captured,index)){
          ended='Tracking stopped with an error: live frame result is missing';break;
        }
        // Yield to the page without buffering another frame.
        await wait(0);
        continue;
      }
      timings.push({frame:index,frame_to_result_seconds:+latency.toFixed(3),capture_interval_seconds:interval===null?null:+interval.toFixed(3)});
      if(polled.json.tracking)trackRender(polled.json.tracking);
      if(window.__trackSnapshot)window.__trackSnapshot.client_timing=timings.slice();
      if(polled.json.status==='failed'){showProblem(polled.json.error||{})}
      else if(typeof polled.json.result_url==='string'&&/^\/runs\/live_photo_[0-9]{8}_[0-9]{6}_[0-9]{6}\/photo_dashboard_live\/index\.html$/.test(polled.json.result_url)){
        const a=document.createElement('a');a.className='link';a.textContent='Open the result of tracking frame '+index;
        a.href=polled.json.result_url;a.target='_blank';a.rel='noopener noreferrer';a.referrerPolicy='no-referrer';links.append(a);
      }
      trackState.textContent='Frame '+index+'/'+total+' completed · frame→result '+latency.toFixed(1)+' s'+
        (interval===null?'':' · between frames '+interval.toFixed(1)+' s');
      if(index<total&&current())await wait(1000);
      if(index<total&&!current()){ended='Tracking stopped';break}
    }
  }finally{
    trackOn=false;trackLoopRunning=false;active=false;
    if(continuousLive){
      liveClear();
      trackState.textContent=gen===trackGen?ended+'.':'Analysis stopped.';
    }else{
      trackState.textContent=ended+'. '+(timings.length?timings.length+' frame(s) processed.':'No frames processed.');
    }
    draw();
  }
}
trackStart.addEventListener('click',()=>{trackLoop()});
trackStop.addEventListener('click',()=>{
  if(!trackOn)return;
  trackOn=false;trackGen++;
  if(continuousLive)liveClear();
  trackState.textContent='Stopping; no new frame will be captured once the frame being processed completes.';
  camDraw();
});
camOpen.addEventListener('click',()=>{camStart()});
camClose.addEventListener('click',()=>camShutdown('Camera turned off.'));
if(camCapture)camCapture.addEventListener('click',camGrab);
if(camAnalyze)camAnalyze.addEventListener('click',()=>processQueue());
window.addEventListener('pagehide',()=>camShutdown('Camera turned off.'));
document.addEventListener('visibilitychange',()=>{
  if(document.visibilityState==='hidden'&&(camStream||camOpening))camShutdown('The camera was turned off because the tab was hidden.');
});
onQueueDraw=camDraw;
camDraw();
'''
    return (source.replace('__CONTINUOUS__', 'true' if continuous else 'false')
            .replace('__PHYSICAL__', 'true' if physical else 'false'))
