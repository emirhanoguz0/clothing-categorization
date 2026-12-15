"""E08 browser-local sequential queue; reuses the single-job HTTP contract."""
import json

from .errors import CATALOG, error_info


def queue_script() -> str:
    return 'const ERRORS=' + json.dumps({key: error_info(key) for key in CATALOG}, ensure_ascii=False) + ';\n' + r'''
const file=document.getElementById('photo'), run=document.getElementById('run');
const state=document.getElementById('state'), log=document.getElementById('log');
const list=document.getElementById('queue'), empty=document.getElementById('queue-empty');
const pickerLabel=document.getElementById('photo-label');
const resume=document.getElementById('resume'), links=document.getElementById('links');
const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const key='garment-photo-pending';
const maxPhotoBytes=30*1024*1024;
const photoTypes=['image/jpeg','image/png'];
const labels={queued:'Queued',uploading:'Uploading',running:'Analyzing',
  done:'Completed',failed:'Error occurred',paused:'Status unknown'};
const number=new Intl.NumberFormat('en-US',{maximumFractionDigits:1});
let entries=[], active=false, blocked=false, pending=null, onQueueDraw=null;
function status(msg){if(state.textContent!==msg)state.textContent=msg}
function phase(item){
  status(labels[item.status]+' · '+(entries.indexOf(item)+1)+' / '+entries.length);
}
function note(message){log.textContent=message;log.hidden=!message}
function problem(code){return Object.hasOwn(ERRORS,code)?ERRORS[code]:ERRORS.INTERNAL_ERROR}
function showProblem(error){
  // Experimental webcam tracking still uses this shared diagnostic.
  const safe=problem(error.code);
  note(safe.message+' '+safe.action+' Code: '+safe.code);
}
function remember(value){
  sessionStorage.setItem(key,JSON.stringify(value));pending=value;
}
function clearPending(){sessionStorage.removeItem(key);pending=null}
function fileSize(bytes){
  if(bytes<1024)return number.format(bytes)+' bytes';
  if(bytes<1024*1024)return number.format(bytes/1024)+' KiB';
  return number.format(bytes/(1024*1024))+' MiB';
}
function releasePreview(item){
  if(!item.previewUrl)return;
  URL.revokeObjectURL(item.previewUrl);
  item.previewUrl=null;
}
function addPreview(item,thumb){
  const selected=item.file;
  if(!selected?.size||selected.size>maxPhotoBytes||!photoTypes.includes(selected.type))return;
  const image=document.createElement('img');
  image.alt='';image.loading='lazy';
  // The browser decodes the local file. No preview bytes go through fetch.
  item.previewUrl=URL.createObjectURL(selected);
  image.addEventListener('load',()=>releasePreview(item),{once:true});
  image.addEventListener('error',()=>{image.remove();releasePreview(item)},{once:true});
  thumb.append(image);
  image.src=item.previewUrl;
}
function addRow(item){
  const row=document.createElement('li');row.className='queue-row';
  const thumb=document.createElement('span');thumb.className='queue-thumb';thumb.setAttribute('aria-hidden','true');
  const fileInfo=document.createElement('div');
  const name=document.createElement('strong');name.className='queue-name';name.textContent=item.name;
  fileInfo.append(name);
  if(item.file){
    const size=document.createElement('span');size.className='queue-size';size.textContent=fileSize(item.file.size);
    fileInfo.append(size);
  }
  const badge=document.createElement('span');badge.className='queue-badge';
  row.append(thumb,fileInfo,badge);list.append(row);
  item.row=row;item.badge=badge;
  addPreview(item,thumb);
}
function drawProblem(item){
  if(!item.code){
    item.errorMessage?.remove();item.detail?.remove();
    item.errorMessage=null;item.detail=null;
    return;
  }
  // Only known E13 text and fixed client codes, never API response messages or traces.
  const safe=problem(item.code);
  if(!item.detail){
    item.errorMessage=document.createElement('p');item.errorMessage.className='queue-problem';
    item.detail=document.createElement('details');item.detail.className='queue-detail';
    const summary=document.createElement('summary');summary.textContent='Technical details';
    item.remedy=document.createElement('p');item.errorCode=document.createElement('p');
    item.detail.append(summary,item.remedy,item.errorCode);
    item.row.append(item.errorMessage,item.detail);
  }
  item.errorMessage.textContent=item.status==='paused'?'The latest analysis status could not be verified.':safe.message;
  item.remedy.textContent=item.status==='paused'?'Check the connection or the server terminal.':safe.action;
  item.errorCode.textContent='Code: '+item.code;
}
function draw(){
  for(const [index,item] of entries.entries()){
    // Keep completed anchors stable while later jobs poll (keyboard focus).
    if(!item.row)addRow(item);
    item.row.dataset.status=item.status;
    item.badge.textContent=labels[item.status];
    drawProblem(item);
    if(item.url&&!item.anchor){
      const a=document.createElement('a');a.className='link';
      a.textContent='Open result';a.setAttribute('aria-label','Open the result of photo '+(index+1));a.href=item.url;
      a.target='_blank';a.rel='noopener noreferrer';a.referrerPolicy='no-referrer';
      item.row.append(a);item.anchor=a;
    }
  }
  list.hidden=!entries.length;empty.hidden=!!entries.length;
  pickerLabel.textContent=entries.length?'Change photos':'Select photos';
  file.disabled=active||blocked;run.disabled=active||blocked||!entries.some(e=>e.status==='queued');
  resume.hidden=!blocked||!pending?.id;
  if(onQueueDraw)onQueueDraw();
}
function stop(item,code){
  item.status='paused';item.code=code;blocked=true;
  status('Queue stopped · status verification required');
  note('The analysis may still be running. '+(pending?.id?'Use the Check status again button.':
    'Check the server terminal. If needed, restart the server and open a new tab.'));
}
async function request(url,options={}){
  const controller=new AbortController();const timer=setTimeout(()=>controller.abort(),30000);
  try{
    const response=await fetch(url,{...options,signal:controller.signal,cache:'no-store',
      redirect:'error',credentials:'same-origin',headers:{...options.headers,'X-Garment-Token':TOKEN}});
    return {response,json:await response.json()};
  }finally{clearTimeout(timer)}
}
async function poll(item){
  let failures=0;const deadline=Date.now()+30*60*1000;
  for(let attempt=0;attempt<360;attempt++){
    if(Date.now()>=deadline){stop(item,'POLL_TIMEOUT');return false}
    let result;
    try{result=await request('/api/status/'+encodeURIComponent(item.id))}
    catch(err){if(++failures>=3){stop(item,'CONNECTION_FAILED');return false}
      await wait(1200*failures);continue}
    const {response,json}=result;failures=0;
    if(!response.ok||!['running','done','failed'].includes(json.status)){
      stop(item,'STATUS_UNAVAILABLE');return false;
    }
    item.status=json.status;item.code=null;
    if(json.status==='failed'){
      item.code=problem(json.error?.code).code;clearPending();return true;
    }
    if(json.status==='done'){
      if(typeof json.result_url==='string' && !/[\r\n]/.test(json.result_url) && /^\/runs\/live_photo_[0-9]{8}_[0-9]{6}_[0-9]{6}\/photo_dashboard_live\/index\.html$/.test(json.result_url)){
        item.url=json.result_url;
      }else{item.status='failed';item.code='RESULT_INVALID'}
      clearPending();return true;
    }
    phase(item);
    draw();
    await wait(Math.min(1200+attempt*200,5000));
  }
  stop(item,'POLL_TIMEOUT');return false;
}
async function processQueue(recover=false){
  if(active||(blocked&&!recover))return;
  if(recover&&(!pending?.id||!entries.some(e=>e.id===pending.id)))return;
  active=true;blocked=false;note('');draw();
  try{
    if(recover){
      const item=entries.find(e=>e.id===pending?.id);
      status('Checking the analysis status');
      if(!item||!await poll(item))return;
    }
    for(const item of entries){
      if(item.status!=='queued')continue;
      if(!item.file.size||item.file.size>maxPhotoBytes){item.status='failed';item.code='PHOTO_SIZE_INVALID';draw();continue}
      if(!photoTypes.includes(item.file.type)){item.status='failed';item.code='PHOTO_FORMAT_INVALID';draw();continue}
      // Persist before POST: an interrupted/ambiguous upload must never be retried.
      remember({id:null});item.status='uploading';phase(item);draw();
      let result;
      try{result=await request('/api/analyze',{method:'POST',headers:{'Content-Type':item.file.type},body:item.file})}
      catch(err){stop(item,'CONNECTION_FAILED');return}
      const {response,json}=result;
      if(!response.ok){
        if(response.status>=500){stop(item,'SERVER_UNAVAILABLE');return}
        clearPending();item.status='failed';item.code=problem(json.error_code).code;draw();continue;
      }
      if(typeof json.job_id!=='string'||json.job_id.length!==24||!(/^[a-f0-9]{24}$/).test(json.job_id)){
        stop(item,'INVALID_JOB_RESPONSE');return;
      }
      item.id=json.job_id;remember({id:item.id});item.status='running';phase(item);draw();
      if(!await poll(item))return;
      draw();
    }
    const done=entries.filter(e=>e.status==='done').length;
    status(entries.length+'/'+entries.length+' completed · '+done+' succeeded · '+(entries.length-done)+' failed');
    file.value=''; // Permit an explicit selection of the same file as a new queue.
  }catch(err){
    blocked=true;status('Queue stopped');
    note('The analysis may still be running. Check the server terminal.');
  }finally{active=false;draw()}
}
function enqueue(chosen,replace){
  // Selection never uploads; only an explicit run/analyze click starts the queue.
  if(active||blocked)return false;
  if(replace){entries.forEach(releasePreview);list.replaceChildren();links.replaceChildren();entries=[]}
  for(const item of chosen)entries.push({file:item,name:item.name,status:'queued'});
  const waiting=entries.filter(e=>e.status==='queued').length;
  note('');status(waiting?waiting+' photo(s) queued':'Ready');draw();
  return true;
}
// E09: one user-captured webcam still joins the same queue/upload contract.
function enqueueCapture(shot){return enqueue([shot],false)}
file.addEventListener('change',()=>{enqueue(Array.from(file.files),true)});
run.addEventListener('click',()=>processQueue());
resume.addEventListener('click',()=>processQueue(true));
window.addEventListener('beforeunload',event=>{if(active||blocked){event.preventDefault();event.returnValue=''}});
window.addEventListener('pagehide',event=>{if(!event.persisted)entries.forEach(releasePreview)});
try{
  pending=JSON.parse(sessionStorage.getItem(key));
  if(pending){
    blocked=true;
    if(typeof pending.id==='string' && pending.id.length===24 && /^[a-f0-9]{24}$/.test(pending.id))entries=[{id:pending.id,name:'Photo from the previous session',status:'paused'}];
    else pending={id:null};
    status('The previous analysis is awaiting a check');
    note(pending.id?'Check the status again.':'Check the server terminal. If needed, restart the server and open a new tab.');
  }
}catch(err){blocked=true;status('Queue stopped');note('Session protection is unavailable. Uploading is disabled in this tab.')}
draw();
'''
