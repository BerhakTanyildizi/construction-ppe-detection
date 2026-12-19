'use strict';
const $=id=>document.getElementById(id), canvas=$('canvas'), ctx=canvas.getContext('2d'), video=$('video');
const frame=document.createElement('canvas'), frameCtx=frame.getContext('2d');
const small=document.createElement('canvas'), smallCtx=small.getContext('2d');
const labels=['Person','Helmet','No helmet','Vest','No vest'];
const colors=['#73d7ff','#c5ff67','#ff7d6b','#45d9c8','#ffb657'];
const statusText={seen:'OK',missing:'Missing',unknown:'Uncertain'};
const statusColor={seen:'#5fe3a1',missing:'#ff7d6b',unknown:'#b4c2cc'};
const note=$('note').textContent, hint=$('hint').textContent;
const post={method:'POST',headers:{'X-Saha':'1'}};
const tracker=new Live.Tracker();
// Live playback: frames waits in a short buffer until boxes for that moment are known.
const live={epoch:0,frames:[],results:[],pool:[],delay:.15,shown:-1,ended:0,times:[],panel:0,current:null,wake:null};
let data=null, review=null, editing=false, fileUrl='', sequence=0, videoMode=false, playing=false, dragging=false;
let draft=null,hovered=-1, lastReview=-1, dirty=false, lastUpload=null;
function busy(message=''){
  $('busy').textContent=message;$('busy').hidden=!message;
}
async function api(url,options){
  const res=await fetch(url,options);
  if(!res.ok)throw Error((await res.json()).detail||'Request failed.');
  return res.json();
}
function el(tag,text,cls){
  const element=document.createElement(tag);element.textContent=text;
  if(cls)element.className=cls;return element;
}
function picture(src){
  const img=new Image();img.src=src;return img.decode().then(()=>img);
}
// Show the canvas as large as the page allows, keeping the controls below it in view.
function fit(){
  const full=document.fullscreenElement===$('stage'),box=$('screen');
  if(full)canvas.style.width=canvas.style.height='0';
  const w=box.clientWidth,h=full?box.clientHeight:Math.max(260,innerHeight-(videoMode?300:290));
  const s=Math.min(w/canvas.width,h/canvas.height,full?9:3);
  canvas.style.width=Math.floor(canvas.width*s)+'px';canvas.style.height=Math.floor(canvas.height*s)+'px';
}
function setSize(W,H){
  // Assigning a size clears a canvas, so do it only when it changes.
  if(canvas.width!==W||canvas.height!==H){canvas.width=frame.width=W;canvas.height=frame.height=H}
  fit();
}
function sizeOf(img,limit){
  const w=img.videoWidth||img.naturalWidth||img.width,h=img.videoHeight||img.naturalHeight||img.height;
  if(!w||!h)throw Error('The browser could not display this file. Convert videos to H.264 MP4.');
  const scale=Math.min(1,limit/Math.max(w,h));return [Math.round(w*scale),Math.round(h*scale)];
}
function grab(img){
  const [W,H]=sizeOf(img,1920);setSize(W,H);
  frameCtx.clearRect(0,0,W,H);frameCtx.drawImage(img,0,0,W,H);
}
function unit(){return canvas.width/(canvas.clientWidth||canvas.width)}
function drawRect(box,color,width=2,dashed=false,fill=false){
  const W=canvas.width,H=canvas.height,k=unit(),[x,y,u,v]=[box[0]*W,box[1]*H,box[2]*W,box[3]*H];
  ctx.save();ctx.strokeStyle=ctx.fillStyle=color;ctx.lineWidth=width*k;
  if(dashed)ctx.setLineDash([6*k,4*k]);
  ctx.strokeRect(x,y,u-x,v-y);
  if(fill){ctx.globalAlpha=.3;ctx.fillRect(x,y,u-x,v-y)}
  ctx.restore();
}
// Write a label where it covers no other label. Without a free place it is skipped, unless forced.
function drawLabel(text,box,color,placed,force=false){
  const W=canvas.width,H=canvas.height,k=unit(),h=20*k;
  ctx.save();ctx.font='700 '+13*k+'px Ubuntu,system-ui,sans-serif';
  const w=ctx.measureText(text).width+10*k,[x,y,u,v]=[box[0]*W,box[1]*H,box[2]*W,box[3]*H];
  const spots=[[x,y-h],[u-w,y-h],[x,y],[x,v],[u-w,v]].map(([a,b])=>[Math.max(0,Math.min(a,W-w)),Math.max(0,Math.min(b,H-h))]);
  const free=([a,b])=>!placed.some(p=>a<p[2]&&a+w>p[0]&&b<p[3]&&b+h>p[1]);
  const spot=spots.find(free)||(force&&spots[2]);
  if(spot){
    const [a,b]=spot;placed.push([a,b,a+w,b+h]);
    ctx.fillStyle=color;ctx.fillRect(a,b,w,h);ctx.fillStyle='#0d181a';ctx.fillText(text,a+5*k,b+14.5*k);
  }
  ctx.restore();
}
function verdict(p){
  const s=p.show||p;
  return s.helmet==='missing'||s.vest==='missing'?'missing':s.helmet==='seen'&&s.vest==='seen'?'seen':'unknown';
}
function drawScene(source,view,still){
  ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(source,0,0,canvas.width,canvas.height);
  if(!view)return;
  const placed=[],equipment=$('boxes').checked?view.detections.filter(d=>d.c):[],word=still&&view.people.length<=4?'Person ':'';
  equipment.forEach(d=>drawRect(d.box,colors[d.c],1.5));
  view.people.forEach(p=>drawRect(p.box,statusColor[verdict(p)],2.5));
  if(view.poses)view.poses.forEach(drawPose);
  view.people.forEach(p=>{if(p.no)drawLabel(word+p.no,p.box,statusColor[verdict(p)],placed,true)});
  if(still)equipment.forEach(d=>drawLabel(labels[d.c]+' '+Math.round(d.score*100)+'%',d.box,colors[d.c],placed));
}
function render(){
  if(playing)return;
  if(!editing){drawScene(frame,data,true);return}
  drawScene(frame,null);
  const placed=[];
  if(review)review.boxes.forEach(([c,...b],i)=>{
    drawRect(b,colors[c],hovered===i?4:2,i>=review.original,hovered===i);drawLabel(String(i+1),b,colors[c],placed,true)});
  if(draft)drawRect(draft,colors[+$('category').value]);
}
// Head points, shoulders and hips of the pose model; the torso outline used by the vest check.
function drawPose(p){
  const W=canvas.width,H=canvas.height,k=unit(),pt=i=>p.kpts[i][2]>=.5?[p.kpts[i][0]*W,p.kpts[i][1]*H]:null;
  ctx.save();ctx.strokeStyle='#e08bff';ctx.lineWidth=2*k;
  for(const [a,b] of [[5,6],[6,12],[12,11],[11,5],[3,5],[4,6]]){
    const A=pt(a),B=pt(b);if(A&&B){ctx.beginPath();ctx.moveTo(...A);ctx.lineTo(...B);ctx.stroke()}
  }
  for(const i of [0,1,2,3,4,5,6,11,12]){
    const P=pt(i);if(!P)continue;
    ctx.fillStyle=i<5?'#73d7ff':'#e08bff';ctx.beginPath();ctx.arc(...P,3*k,0,7);ctx.fill();
  }
  ctx.restore();
}
function showModel(m){
  const text=m.name+' · '+m.imgsz+' px';
  $('modelTag').replaceChildren(el('i',''),' Local · '+text);
  $('modelTag').title=m.file+' · SHA-256 '+m.sha256.slice(0,12)+' · '+m.device;
  $('version').textContent=text;
}
function tile(id,n){$(id).textContent=n;$(id).parentNode.classList.toggle('alert',id!=='count'&&n>0)}
function showPanel(res){
  const people=res.people.filter(p=>p.no).sort((a,b)=>a.no-b.no);
  tile('count',people.length);
  tile('noHelmet',people.filter(p=>p.show.helmet==='missing').length);
  tile('noVest',people.filter(p=>p.show.vest==='missing').length);
  $('meta').textContent=res.detections.length+' boxes · '+(playing?'':res.ms+' ms · ')+res.model.key.toUpperCase();
  const top=$('people').scrollTop;
  $('people').replaceChildren(...people.map(p=>{
    const row=el('div','','person');row.append(el('b',p.no));
    for(const key of ['helmet','vest'])row.append(el('span',statusText[p.show[key]],'pill '+p.show[key]));
    const why=[['Helmet','helmet'],['Vest','vest']].filter(([,k])=>p.show[k]==='unknown'&&p.notes&&p.notes[k]).map(([n,k])=>n+': '+p.notes[k]);
    if(why.length&&!playing)row.append(el('div',why.join(' · '),'why'));
    return row;
  }));
  if(!people.length)$('people').append(el('p',playing?'Looking for people…':'No person detected. Check the image.'));
  $('people').scrollTop=top;
}
function buttons(on){
  for(const id of ['approve','skip','savePng','json','play','seek','conf','pose','prev','next'])$(id).disabled=!on;
  if(on&&review){$('prev').disabled=review.i===0;$('next').disabled=review.i+1===review.total}
}
function clock(t){
  const f=s=>Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0');
  if(!dragging)$('seek').value=t;
  $('clock').textContent=f(t)+' / '+f(video.duration||0);
}
function stop(){
  playing=false;live.epoch++;video.pause();clearLive();
  $('play').textContent='Play';$('liveBadge').hidden=true;
}
function failure(e,s){
  if(s!==sequence)return;
  stop();busy(e.message||'Could not open the file.');buttons(false);$('prev').disabled=$('next').disabled=false;
}
async function analyse(source,quality){
  const jpeg=await new Promise(done=>source.toBlob(done,'image/jpeg',quality));
  if(!jpeg)throw Error('Could not capture the frame. Open the file again.');
  return api('/predict?threshold='+($('conf').value/100)+'&pose='+$('pose').checked,{...post,body:jpeg});
}
// Photo, first video frame, pause and seek: one full-quality analysis of the frame on screen.
async function predict(s){
  if(s!==sequence||editing)return;
  const t=videoMode?video.currentTime:null,res=await analyse(frame,.95);
  if(s!==sequence||playing)return;
  res.time=t;tracker.update(res.people,t||0,true);data=res;
  busy();showModel(res.model);render();showPanel(res);buttons(true);
}
function still(){
  const s=++sequence;
  try{grab(video);clock(video.currentTime);predict(s).catch(e=>failure(e,s))}catch(e){failure(e,s)}
}
function clearLive(){
  live.pool.push(...live.frames.map(f=>f.c));live.pool.length=Math.min(live.pool.length,40);
  live.frames=[];live.results=[];live.shown=-1;live.ended=0;
}
// Keep each new video frame (at most ~33 per second) until it is its turn on screen.
function capture(epoch,t){
  if(!playing||epoch!==live.epoch)return;
  const last=live.frames[live.frames.length-1];
  if(!video.seeking&&(!last||t-last.t>=.029)){
    // 1280 px is enough while moving and keeps 4K files fluent; pausing shows full detail.
    const c=live.pool.pop()||document.createElement('canvas'),[W,H]=sizeOf(video,1280);
    if(c.width!==W||c.height!==H){c.width=W;c.height=H}
    c.getContext('2d').drawImage(video,0,0,c.width,c.height);
    live.frames.push({t,wall:performance.now(),c});
    if(live.wake){live.wake();live.wake=null}
  }
  listen(epoch);
}
function listen(epoch){
  if(video.requestVideoFrameCallback)video.requestVideoFrameCallback((_,m)=>capture(epoch,m.mediaTime));
  else requestAnimationFrame(()=>capture(epoch,video.currentTime));
}
// Always analyse the newest frame; frames that arrive meanwhile are shown with blended boxes.
async function analyseLoop(epoch){
  let done=-1;
  while(playing&&epoch===live.epoch){
    const f=live.frames[live.frames.length-1];
    if(!f||f.t===done){await new Promise(ok=>{live.wake=ok;setTimeout(ok,100)});continue}
    done=f.t;
    const [W,H]=sizeOf(f.c,960);if(small.width!==W||small.height!==H){small.width=W;small.height=H}
    smallCtx.drawImage(f.c,0,0,W,H);
    const res=await analyse(small,.92);
    if(!playing||epoch!==live.epoch)return;
    const now=performance.now(),gap=live.results.length?f.t-live.results[live.results.length-1].time:0;
    if(gap<0)continue;
    res.time=f.t;tracker.update(res.people,f.t);live.results.push(res);
    live.times=live.times.filter(x=>now-x<1000);live.times.push(now);
    const need=Math.min(1,((now-f.wall)/1000+Math.min(gap,.5))*1.1+.02);
    live.delay+=(need-live.delay)*(need>live.delay?.35:.05);
  }
}
function displayLoop(epoch){
  if(!playing||epoch!==live.epoch)return;
  requestAnimationFrame(()=>displayLoop(epoch));
  const last=live.frames[live.frames.length-1];if(!last)return;
  const now=performance.now(),t=last.t+Math.min((now-last.wall)/1000,live.ended?9:.25)-live.delay;
  let i=live.frames.length-1;while(i>=0&&live.frames[i].t>t)i--;
  if(i<0)return;
  const f=live.frames[i];
  live.pool.push(...live.frames.splice(0,i).map(x=>x.c));
  if(f.t!==live.shown){
    live.shown=f.t;
    let a=-1;live.results.forEach((r,n)=>{if(r.time<=f.t)a=n});
    const A=live.results[a],B=live.results[a+1];live.results.splice(0,Math.max(0,a));
    let view=null,near=null;
    if(A&&B){
      const k=(f.t-A.time)/(B.time-A.time);near=k<.5?A:B;
      view={people:Live.blend(A.people,B.people,k,()=>0),poses:near.poses,
        detections:Live.blend(A.detections.filter(d=>d.c),B.detections.filter(d=>d.c),k,d=>d.c)};
    }else{near=A&&f.t-A.time<.6?A:B&&B.time-f.t<.2?B:null;view=near}
    drawScene(f.c,view,false);clock(f.t);
    if(near){live.current=near;if(now-live.panel>250){live.panel=now;showPanel(near)}}
    $('liveBadge').lastChild.textContent='Live · '+live.times.filter(x=>now-x<1000).length+' analyses/s';
  }
  if(live.ended&&live.frames.length===1)pause();
}
function play(){
  if(video.ended||video.currentTime>=video.duration-.05){tracker.reset();video.currentTime=0}
  sequence++;stop();playing=true;busy();const epoch=live.epoch;
  if(data&&data.time!==null&&Math.abs(data.time-video.currentTime)<.1)live.results=[data];
  live.current=data;live.times=[];$('play').textContent='Pause';$('liveBadge').hidden=false;
  listen(epoch);displayLoop(epoch);
  analyseLoop(epoch).catch(e=>{if(epoch===live.epoch)failure(e,sequence)});
  video.play().catch(e=>{if(epoch===live.epoch)failure(Error('Could not play the video.'),sequence)});
}
function pause(){stop();still()}
function load(src,name,isVideo=false){
  const s=++sequence;stop();tracker.reset();data=null;videoMode=isVideo;review=null;
  video.onloadeddata=video.onseeked=video.onerror=video.onended=null;video.removeAttribute('src');video.load();
  $('people').replaceChildren();for(const id of ['count','noHelmet','noVest'])tile(id,0);$('meta').textContent='';
  $('videoBar').hidden=!isVideo;$('filename').textContent=name;
  buttons(false);busy(isVideo?'Opening video…':'Analysing image…');
  if(isVideo){
    // A frame grabbed at loadeddata can still be blank (seen in Chrome). Analyse after a short
    // seek instead: 'seeked' fires once the frame is decoded.
    video.onloadeddata=()=>{
      try{sizeOf(video,1920)}catch(e){failure(e,s);return}
      $('seek').max=video.duration;video.currentTime=Math.min(.001,video.duration/2);
    };
    video.onseeked=()=>{if(editing||video.getAttribute('src')!==src)return;if(playing)clearLive();else still()};
    video.onended=()=>{live.ended=1};
    video.onerror=()=>failure(Error('Could not open the video. Try H.264 MP4 or WebM.'),sequence);
    video.src=src;
  }else picture(src).then(img=>{if(s===sequence){grab(img);render();return predict(s)}}).catch(e=>failure(e,s));
}
function openFile(f){
  if(!f||editing)return;
  if(fileUrl)URL.revokeObjectURL(fileUrl);
  fileUrl=URL.createObjectURL(f);lastUpload=[fileUrl,f.name,f.type.startsWith('video/')];load(...lastUpload);
}
$('file').onchange=e=>{openFile(e.target.files[0]);e.target.value=''};
$('upload').onclick=()=>$('file').click();
$('screen').ondragover=e=>e.preventDefault();
$('screen').ondrop=e=>{e.preventDefault();openFile(e.dataTransfer.files[0])};
document.querySelectorAll('[data-ex]').forEach(b=>b.onclick=()=>{lastUpload=null;load('/example/'+b.dataset.ex,'Example '+(+b.dataset.ex+1))});
$('boxes').onchange=render;
$('conf').oninput=()=>$('percent').textContent=$('conf').value+'%';
$('conf').onchange=$('pose').onchange=()=>{
  if(playing)return; // the next analysed frame already uses the new setting
  const s=++sequence;busy('Updating result…');buttons(false);predict(s).catch(e=>failure(e,s));
};
$('play').onclick=()=>playing?pause():play();
$('seek').onpointerdown=()=>{dragging=true};
window.addEventListener('pointerup',()=>{dragging=false});
$('seek').oninput=()=>{tracker.reset();if(playing)clearLive();video.currentTime=+$('seek').value};
$('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('stage').requestFullscreen();
document.onfullscreenchange=()=>{$('full').textContent=document.fullscreenElement?'Exit full screen':'Full screen';fit();render()};
window.onresize=()=>{fit();render()};
document.onkeydown=e=>{
  if(e.code==='Space'&&videoMode&&!editing&&!$('play').disabled&&!e.target.closest('button,input,select')){e.preventDefault();$('play').click()}
};
function download(url,name){
  const a=el('a','');a.href=url;a.download=name;a.click();
}
$('savePng').onclick=()=>{const url=canvas.toDataURL('image/png');if(playing)pause();download(url,'saha-frame.png')};
$('json').onclick=()=>{
  const shown=playing?live.current:data;if(playing)pause();if(!shown)return;
  const {model,people,time,...rest}=shown;
  const result={file:$('filename').textContent,model,threshold:+$('conf').value/100,time,
    coordinates:'xyxy normalized',classes:['person','helmet','no_helmet','vest','no_vest'],
    people:people.map(({no,show,...p})=>videoMode?{...p,track:no,last_second:show}:p),...rest};
  const url=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:'application/json'}));
  download(url,'saha-result.json');setTimeout(()=>URL.revokeObjectURL(url),1000);
};
labels.forEach((s,i)=>$('category').add(new Option(s,i)));
function refresh(){
  render();$('boxlist').replaceChildren();
  review.boxes.forEach(([c],i)=>{
    const row=el('div','','box row');
    const del=el('button','×');del.title='Kutuyu sil';del.onclick=()=>{
      if(i<review.original)review.original--;
      review.boxes.splice(i,1);dirty=true;hovered=-1;refresh();
    };
    row.append(el('span',(i+1)+' · '+labels[c]+(i>=review.original?' • proposal':'')),del);
    row.onmouseenter=()=>{hovered=i;render()};row.onmouseleave=()=>{hovered=-1;render()};
    $('boxlist').append(row);
  });
  $('state').textContent=dirty?'Unsaved edit':review.state===null?'Awaiting review':review.state?'Approved':'Excluded from training';
  $('meta').textContent=review.boxes.length+' boxes';
}
function discard(){return !dirty||confirm('Discard unsaved edits?')}
async function navigate(i){
  if(!discard())return;
  dirty=false;draft=null;review=null;hovered=-1;buttons(false);
  const s=++sequence;busy('Preparing labels…');
  try{
    const r=await api('/review/'+i),img=await picture('/review/'+r.i+'/image');
    if(s!==sequence)return;
    review=r;lastReview=r.i;grab(img);refresh();busy();buttons(true);
    $('index').textContent=(r.i+1)+' / '+r.total;$('filename').textContent=r.key;
    $('hint').textContent=r.source+' · '+(r.split==='val'?'Validation · model proposals off':'Training · review the model proposals');
  }catch(e){failure(e,s)}
}
function point(e){
  const b=canvas.getBoundingClientRect();
  return [(e.clientX-b.x)/b.width,(e.clientY-b.y)/b.height].map(n=>Math.min(1,Math.max(0,n)));
}
canvas.onpointerdown=e=>{
  if(!editing||!review||e.button!==0||$('approve').disabled)return;
  canvas.setPointerCapture(e.pointerId);const p=point(e);draft=[...p,...p];
};
canvas.onpointermove=e=>{if(draft){draft.splice(2,2,...point(e));render()}};
canvas.onpointercancel=()=>{draft=null;render()};
canvas.onpointerup=e=>{
  if(!draft)return;
  const [x,y]=draft,[u,v]=point(e);draft=null;
  if(Math.abs(x-u)*frame.width>=3&&Math.abs(y-v)*frame.height>=3){
    review.boxes.splice(review.original++,0,[+$('category').value,Math.min(x,u),Math.min(y,v),Math.max(x,u),Math.max(y,v)]);
    dirty=true;
  }
  refresh();
};
async function decide(approved){
  if(!review)return;
  const empty=!review.boxes.length;
  if(approved&&empty&&!confirm('Does the image really contain none of the five classes?'))return;
  const r=review,s=sequence;buttons(false);
  try{
    await api('/review/'+r.i,{method:'POST',headers:{'Content-Type':'application/json','X-Saha':'1'},
      body:JSON.stringify({sha:r.sha,boxes:r.boxes,approved,empty})});
    if(s!==sequence)return;
    dirty=false;
    if(r.i+1<r.total)navigate(r.i+1);
    else{r.state=approved;refresh();buttons(true)}
  }catch(e){if(s===sequence){$('state').textContent=e.message;buttons(true)}}
}
$('approve').onclick=()=>decide(true);$('skip').onclick=()=>decide(false);
$('next').onclick=()=>navigate(lastReview+1);$('prev').onclick=()=>navigate(Math.max(0,lastReview-1));
function mode(edit){
  if(edit===editing||!discard())return;
  stop();dirty=false;editing=edit;draft=null;if(edit)videoMode=false;
  $('analyze').classList.toggle('active',!edit);$('review').classList.toggle('active',edit);
  $('examples').hidden=$('results').hidden=$('upload').hidden=$('legend').hidden=$('full').hidden=edit;
  $('editor').hidden=$('move').hidden=!edit;$('videoBar').hidden=true;
  canvas.style.touchAction=edit?'none':'pan-y';canvas.style.cursor=edit?'crosshair':'default';
  $('title').textContent=edit?'Label review':'Helmet and vest check';
  $('note').textContent=edit?'Draw missing-equipment boxes only for a visible head or torso. Never label a whole person as a bare head. Approved frames go into the next data package.':note;
  if(edit)navigate(lastReview);
  else{
    $('hint').textContent=hint;
    load(...(lastUpload||['/example/2','Example 3']));
  }
}
$('review').onclick=()=>mode(true);$('analyze').onclick=()=>mode(false);
$('export').onclick=async()=>{
  if(dirty){$('zip').textContent='Approve or undo the edit first.';return}
  $('export').disabled=true;$('zip').textContent='Packaging the saved labels…';
  try{const r=await api('/export',post);$('zip').textContent='Saved · '+r.file}
  catch(e){$('zip').textContent=e.message}
  finally{$('export').disabled=false}
};
window.onbeforeunload=e=>{if(dirty){e.preventDefault();e.returnValue=true}};
api('/model').then(showModel).catch(e=>$('modelTag').replaceChildren(el('i',''),' Model unavailable: '+e.message));
load('/example/2','Example 3');
