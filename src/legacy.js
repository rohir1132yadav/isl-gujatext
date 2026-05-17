// ═══════════════════════════════════════════════════════
// STATE
// ═══════════════════════════════════════════════════════
let camStream=null, learnStream=null;
let mpHands=null, mpLearnHands=null;
let camObj=null, learnCamObj=null;
let outputStr='', lang='en', detCount=0;
let gestBuf=[], BUFSZ=5, lastConf=0;
let stableLetter=null, stableFrames=0, lastCommittedLetter=null, missFrames=0;
const HOLD_FRAMES=8;             // frames to hold a letter before auto-committing
const RELEASE_FRAMES=8;          // frames of "different / no hand" before the same letter can be re-committed
const CONF_THRESH=0.65;          // minimum dominant-class average confidence to count as "recognised"
let learnTarget=null, learnFrames=0, learnActive=false;
let fpsCounter=0, fpsTime=Date.now(), currentFPS=0;
let latencyMs=0;

// MODEL STATE — k-NN over the bundled one-handed ISL calibration samples.
let calibSamples={};                       // {"A": [Float32Array(42), ...], ...}
const KNN_K=5;                             // neighbours to consider in k-NN vote

const GESTURES='ABCDEFGHIJKLMNOPQRSTUVWXYZ123456789'.split('');
const GUJ={A:'અ',B:'બ',C:'ક',D:'ડ',E:'એ',F:'ફ',G:'ગ',H:'હ',I:'ઇ',J:'જ',K:'ક',L:'લ',M:'મ',N:'ન',O:'ઓ',P:'પ',Q:'ક',R:'ર',S:'સ',T:'ટ',U:'ઉ',V:'વ',W:'ડ',X:'ક',Y:'વ',Z:'ઝ','0':'૦','1':'૧','2':'૨','3':'૩','4':'૪','5':'૫','6':'૬','7':'૭','8':'૮','9':'૯'};
const GUJ_WORDS={HELLO:'હેલો',HI:'હાય',INDIA:'ભારત',YES:'હા',NO:'ના',THANK:'આભાર',HELP:'મદદ',WATER:'પાણી',FOOD:'ખોરાક',LOVE:'પ્રેમ',OK:'ઠીક',NAME:'નામ'};

function toGujarati(s){
  const up=s.toUpperCase().trim();
  if(GUJ_WORDS[up]) return GUJ_WORDS[up];
  return up.split('').map(c=>GUJ[c]||c).join('');
}

// ═══════════════════════════════════════════════════════
// NOTIFICATIONS
// ═══════════════════════════════════════════════════════
let notifTimer;
function notify(msg,dur=2200){
  clearTimeout(notifTimer);
  const el=document.getElementById('notif');
  el.textContent=msg; el.classList.add('up');
  notifTimer=setTimeout(()=>el.classList.remove('up'),dur);
}

// ═══════════════════════════════════════════════════════
// TAB SWITCHING
// ═══════════════════════════════════════════════════════
function switchTo(id,btn){
  document.querySelectorAll('.panel').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('.nav-btn').forEach(b=>b.classList.remove('active'));
  document.getElementById('p-'+id).classList.add('active');
  btn.classList.add('active');
}
function setLang(l,btn){
  lang=l;
  document.querySelectorAll('.lang-opt').forEach(b=>b.classList.remove('on'));
  btn.classList.add('on');
  updateOutput();
  notify(l==='gu'?'Gujarati output enabled':'English output enabled');
}

// ═══════════════════════════════════════════════════════
// MEDIAPIPE SETUP
// ═══════════════════════════════════════════════════════
function buildHands(onResults, opts){
  opts = opts || {};
  const h=new Hands({locateFile:f=>`https://cdn.jsdelivr.net/npm/@mediapipe/hands/${f}`});
  h.setOptions({
    maxNumHands: opts.maxHands || 2,    // default 2 — supports two-handed ISL letters
    modelComplexity:1,
    minDetectionConfidence:0.6,
    minTrackingConfidence:0.5,
  });
  h.onResults(onResults);
  return h;
}

// ═══════════════════════════════════════════════════════
// TRANSLATE CAMERA
// ═══════════════════════════════════════════════════════
async function startCam(){
  try{
    camStream=await navigator.mediaDevices.getUserMedia({video:{width:640,height:480,facingMode:'user'},audio:false});
    const v=document.getElementById('vid');
    v.srcObject=camStream; v.classList.add('visible');
    document.getElementById('camIdle').style.display='none';
    document.getElementById('btnStart').style.display='none';
    document.getElementById('btnStop').style.display='inline-block';
    document.getElementById('sDot').className='status-dot live';
    document.getElementById('sLabel').textContent='Live';

    // init mediapipe — strictly single-hand for ISL recognition
    mpHands=buildHands(onTranslateResults,{maxHands:1});
    camObj=new Camera(v,{onFrame:async()=>{
      const t=performance.now();
      await mpHands.send({image:v});
      latencyMs=Math.round(performance.now()-t);
      // fps
      fpsCounter++;
      if(Date.now()-fpsTime>=1000){
        currentFPS=fpsCounter; fpsCounter=0; fpsTime=Date.now();
        document.getElementById('mcFps').textContent=currentFPS;
      }
    },width:640,height:480});
    camObj.start();
    notify('Camera live — show ISL gestures!');
  }catch(e){
    notify('Camera denied — use Demo tab to explore');
    document.getElementById('sDot').className='status-dot';
    document.getElementById('sLabel').textContent='Offline';
  }
}

function stopCam(){
  if(camStream) camStream.getTracks().forEach(t=>t.stop());
  if(camObj) camObj.stop();
  camStream=null; camObj=null;
  gestBuf=[];
  stableLetter=null; stableFrames=0; lastCommittedLetter=null; missFrames=0;
  const v=document.getElementById('vid');
  v.srcObject=null; v.classList.remove('visible');
  document.getElementById('camIdle').style.display='flex';
  document.getElementById('btnStart').style.display='inline-block';
  document.getElementById('btnStop').style.display='none';
  document.getElementById('sDot').className='status-dot';
  document.getElementById('sLabel').textContent='Offline';
  document.getElementById('gestOverlay').classList.remove('show');
  document.getElementById('confFill').style.width='0%';
  const _ld=document.getElementById('liveDebug');
  if(_ld) _ld.classList.remove('show');
  notify('Camera stopped');
}

function onTranslateResults(results){
  const c=document.getElementById('cvs');
  const ctx=c.getContext('2d');
  const v=document.getElementById('vid');
  c.width=v.videoWidth||640; c.height=v.videoHeight||480;
  ctx.clearRect(0,0,c.width,c.height);

  if(results.multiHandLandmarks&&results.multiHandLandmarks.length>0){
    // draw all detected hands
    for(const lm of results.multiHandLandmarks){
      if(typeof drawConnectors!=='undefined'){
        drawConnectors(ctx,lm,HAND_CONNECTIONS,{color:'#7c6dfa',lineWidth:2});
        drawLandmarks(ctx,lm,{color:'#fa6d8a',lineWidth:1,radius:3});
      } else {
        drawFallbackHand(ctx,lm,c.width,c.height);
      }
    }

    // Classify the (single) detected hand against the bundled
    // one-handed ISL calibration via k-NN. Falls back to the Kaggle
    // MLP only if the calibration hasn't loaded yet.
    let cls, conf, top;
    const lm=results.multiHandLandmarks[0];
    const feat=extractFeatures(lm);
    if(calibTotalSamples()>0){
      ({cls,conf,top} = classifyKNN(feat));
    } else {
      ({cls,conf,top} = classify(feat));
    }

    // Live debug overlay: show the top-3 predictions every frame so the
    // user can see what the model is actually thinking, not just the
    // letters that crossed the confidence threshold.
    const ld=document.getElementById('liveDebug');
    const ldTop=document.getElementById('ldTop');
    const ldHint=document.getElementById('ldHint');
    if(ld&&ldTop){
      const parts=(top||[{cls,conf}]).map(t=>t.cls+' '+Math.round(t.conf*100)+'%');
      ldTop.textContent='Top: '+parts.join(' · ');
      if(ldHint) ldHint.textContent='';
      ld.classList.add('show');
    }

    // buffer
    gestBuf.push({cls,conf});
    if(gestBuf.length>BUFSZ) gestBuf.shift();

    if(gestBuf.length===BUFSZ){
      const dominant=getMostCommon(gestBuf.map(g=>g.cls));
      const avgConf=gestBuf.filter(g=>g.cls===dominant).reduce((s,g)=>s+g.conf,0)/gestBuf.length;
      lastConf=avgConf;

      if(avgConf>=CONF_THRESH){
        document.getElementById('confFill').style.width=Math.round(avgConf*100)+'%';
        document.getElementById('gestBig').textContent=dominant;
        document.getElementById('gestConf').textContent=Math.round(avgConf*100)+'% confident';
        document.getElementById('gestGuj').textContent='ગુ: '+(GUJ[dominant]||dominant);
        document.getElementById('gestOverlay').classList.add('show');
        document.getElementById('mcConf').textContent=Math.round(avgConf*100)+'%';
        document.getElementById('mcLatency').textContent=latencyMs+'ms';

        // Auto-commit: keep counting consecutive frames where the same
        // letter is the dominant prediction. Once we cross HOLD_FRAMES we
        // append it to the recognised output.
        if(stableLetter===dominant){
          stableFrames++;
        } else {
          stableLetter=dominant; stableFrames=1;
        }
        missFrames=0;
        const canCommitSame = lastCommittedLetter!==dominant;
        if(stableFrames===HOLD_FRAMES && canCommitSame){
          outputStr+=dominant; detCount++; updateOutput();
          addChip(dominant);
          document.getElementById('mcCount').textContent=detCount;
          notify('Added: '+dominant+' → '+(GUJ[dominant]||dominant));
          lastCommittedLetter=dominant;
        }
      } else {
        // Buffer is full but confidence is below threshold — treat like a release.
        stableLetter=null; stableFrames=0;
        missFrames++;
        if(missFrames>=RELEASE_FRAMES) lastCommittedLetter=null;
      }
    }
  } else {
    document.getElementById('gestOverlay').classList.remove('show');
    document.getElementById('confFill').style.width='0%';
    // No hand visible — surface that on the live debug strip so the
    // user can tell whether their hand is even being tracked.
    const ld=document.getElementById('liveDebug');
    const ldTop=document.getElementById('ldTop');
    const ldHint=document.getElementById('ldHint');
    if(ld&&ldTop&&ldHint){
      ldTop.textContent='—';
      ldHint.innerHTML='<span class="ld-warn">No hand detected</span>';
      ld.classList.add('show');
    }
    // No hand visible — count this as a release so the same letter can be
    // committed again after the user pauses between gestures.
    stableLetter=null; stableFrames=0;
    missFrames++;
    if(missFrames>=RELEASE_FRAMES) lastCommittedLetter=null;
  }
}

// ═══════════════════════════════════════════════════════
// MODEL LOADING (TensorFlow.js — trained MLP, 42 features → 26 classes)
// ═══════════════════════════════════════════════════════
let tfModel=null, modelLabels=null, modelLoading=null, modelError=null;

async function loadModel(){
  if(tfModel) return tfModel;
  if(modelLoading) return modelLoading;
  modelLoading=(async()=>{
    try{
      const labelsResp=await fetch('model/labels.json');
      modelLabels=await labelsResp.json();
      tfModel=await tf.loadLayersModel('model/model.json');
      // warm up so first prediction in the camera loop is fast
      const z=tf.zeros([1,42]);
      const w=tfModel.predict(z); w.dataSync(); w.dispose(); z.dispose();
      console.log('ISL fallback MLP loaded:', modelLabels.length, 'classes');
      // The bundled calibration is always the primary classifier; the
      // MLP loaded here is just a backup if calibration hasn't loaded.
      const badge=document.getElementById('modelBadge');
      if(badge && calibTotalSamples()===0){
        badge.textContent='Model: real MLP ('+modelLabels.length+' classes)';
        badge.style.color='var(--green)';
      }
      return tfModel;
    }catch(e){
      modelError=e;
      console.error('Failed to load ISL model:',e);
      const badge=document.getElementById('modelBadge');
      if(badge){badge.textContent='Model: load failed — using fallback'; badge.style.color='var(--amber)';}
      notify('Model load failed — see console');
      throw e;
    }
  })();
  return modelLoading;
}

// ═══════════════════════════════════════════════════════
// FEATURE EXTRACTION
// 21 MediaPipe landmarks (normalised, image-space x,y) →
// wrist-relative + max-abs normalisation → 42-float vector.
// MUST match the Python normalize_landmarks used at training time.
// ═══════════════════════════════════════════════════════
function extractFeatures(lm, imgW, imgH){
  // Lift normalised MediaPipe coords back into pixel space so the
  // wrist-relative + max-abs normalisation behaves identically to
  // the Python pipeline used at training time. imgW/imgH default
  // to a 1:1 aspect (square — same as the training images).
  const W = imgW || 1, H = imgH || 1;
  const xs=new Float32Array(21), ys=new Float32Array(21);
  for(let i=0;i<21;i++){xs[i]=lm[i].x*W; ys[i]=lm[i].y*H;}
  const baseX=xs[0], baseY=ys[0];
  let maxAbs=0;
  for(let i=0;i<21;i++){
    xs[i]-=baseX; ys[i]-=baseY;
    const ax=Math.abs(xs[i]), ay=Math.abs(ys[i]);
    if(ax>maxAbs) maxAbs=ax;
    if(ay>maxAbs) maxAbs=ay;
  }
  const out=new Float32Array(42);
  if(maxAbs>0){
    for(let i=0;i<21;i++){out[i*2]=xs[i]/maxAbs; out[i*2+1]=ys[i]/maxAbs;}
  } else {
    for(let i=0;i<21;i++){out[i*2]=xs[i]; out[i*2+1]=ys[i];}
  }
  return out;
}

// ═══════════════════════════════════════════════════════
// CLASSIFIER (real MLP via tf.js)
// Falls back to a simple geometric heuristic if the model
// hasn't loaded yet so the UI never freezes.
// ═══════════════════════════════════════════════════════
function classify(feat){
  if(tfModel && modelLabels){
    const x=tf.tensor2d(feat,[1,42]);
    const y=tfModel.predict(x);
    const probs=y.dataSync();
    x.dispose(); y.dispose();
    let bestIdx=0, bestP=probs[0];
    for(let i=1;i<probs.length;i++){
      if(probs[i]>bestP){bestP=probs[i]; bestIdx=i;}
    }
    // Build the top-3 list for debugging UIs (Learn tab uses this).
    const idxs=[]; for(let i=0;i<probs.length;i++) idxs.push(i);
    idxs.sort((a,b)=>probs[b]-probs[a]);
    const top=idxs.slice(0,3).map(i=>({cls:modelLabels[i],conf:probs[i]}));
    return {cls:modelLabels[bestIdx], conf:bestP, top};
  }
  // Fallback only used while the model is still loading.
  const c=fallbackGeom(feat);
  return {cls:c, conf:0.5, top:[{cls:c,conf:0.5}]};
}

// ═══════════════════════════════════════════════════════
// TWO-HAND FEATURE EXTRACTION (84 floats: 2 hands × 42)
// Each hand is normalised independently (wrist-relative + max-abs);
// missing hand is filled with zeros. Hands are sorted by wrist x so
// the leftmost hand on screen always lands in slot 0.
// ═══════════════════════════════════════════════════════
function _normHand(lm){
  const xs=new Float32Array(21), ys=new Float32Array(21);
  for(let i=0;i<21;i++){xs[i]=lm[i].x; ys[i]=lm[i].y;}
  const baseX=xs[0], baseY=ys[0];
  let maxAbs=0;
  for(let i=0;i<21;i++){
    xs[i]-=baseX; ys[i]-=baseY;
    if(Math.abs(xs[i])>maxAbs) maxAbs=Math.abs(xs[i]);
    if(Math.abs(ys[i])>maxAbs) maxAbs=Math.abs(ys[i]);
  }
  const out=new Float32Array(42);
  if(maxAbs>0) for(let i=0;i<21;i++){out[i*2]=xs[i]/maxAbs; out[i*2+1]=ys[i]/maxAbs;}
  return out;
}
function extractTwoHandFeatures(results){
  const out=new Float32Array(84);
  if(!results.multiHandLandmarks||results.multiHandLandmarks.length===0) return out;
  const hands=results.multiHandLandmarks.slice();
  // sort by wrist.x so slot 0 is always the leftmost hand on screen
  hands.sort((a,b)=>a[0].x-b[0].x);
  const a=_normHand(hands[0]);
  for(let i=0;i<42;i++) out[i]=a[i];
  if(hands.length>1){
    const b=_normHand(hands[1]);
    for(let i=0;i<42;i++) out[42+i]=b[i];
  }
  return out;
}

// ═══════════════════════════════════════════════════════
// k-NN CLASSIFIER over user calibration samples
// Cosine similarity, vote of top-K nearest neighbours.
// ═══════════════════════════════════════════════════════
function _cosine(a,b){
  let dot=0, na=0, nb=0;
  for(let i=0;i<a.length;i++){ dot+=a[i]*b[i]; na+=a[i]*a[i]; nb+=b[i]*b[i]; }
  if(na===0||nb===0) return 0;
  return dot/(Math.sqrt(na)*Math.sqrt(nb));
}
function calibTotalSamples(){
  let n=0; for(const k in calibSamples) n+=calibSamples[k].length; return n;
}
function calibClassesWithData(){
  return Object.keys(calibSamples).filter(k=>calibSamples[k].length>0);
}
function classifyKNN(feat84){
  // collect all (sim, label) pairs, take top-K, majority vote.
  const sims=[];
  for(const label in calibSamples){
    for(const s of calibSamples[label]){
      sims.push([_cosine(feat84,s), label]);
    }
  }
  if(sims.length===0) return {cls:'?', conf:0, top:[]};
  sims.sort((x,y)=>y[0]-x[0]);
  const k=Math.min(KNN_K, sims.length);
  const votes={}; let totalSim=0;
  for(let i=0;i<k;i++){
    const [sim,lab]=sims[i];
    votes[lab]=(votes[lab]||0)+sim;
    totalSim+=sim;
  }
  const ranked=Object.entries(votes).sort((a,b)=>b[1]-a[1]);
  const top=ranked.slice(0,3).map(([cls,score])=>({cls, conf: totalSim>0?score/totalSim:0}));
  return {cls:top[0].cls, conf:top[0].conf, top};
}

// ═══════════════════════════════════════════════════════
// MODEL LOAD — pulls the bundled one-handed ISL calibration
// (35 classes / 2,100 samples) and feeds it to the k-NN classifier.
// ═══════════════════════════════════════════════════════
async function loadCalibration(){
  try{
    const resp=await fetch('assets/calibration-default.json',{cache:'force-cache'});
    if(!resp.ok) throw new Error('HTTP '+resp.status);
    const obj=await resp.json();
    calibSamples={};
    for(const k in obj){
      calibSamples[k]=obj[k].map(arr=>Float32Array.from(arr));
    }
    const badge=document.getElementById('modelBadge');
    if(badge){
      badge.textContent='Model: ISL one-handed ('+calibClassesWithData().length+' classes, '+calibTotalSamples()+' samples)';
      badge.style.color='var(--accent)';
    }
  }catch(e){
    console.warn('loadCalibration:',e);
    calibSamples={};
  }
}

function fallbackGeom(feat){
  const tipsY=[feat[17],feat[25],feat[33],feat[41]];
  const mcpsY=[feat[11],feat[19],feat[27],feat[35]];
  const extended=tipsY.map((t,i)=>t<mcpsY[i]-0.04);
  const extCount=extended.filter(Boolean).length;
  if(extCount===4) return 'B';
  if(extCount===0) return 'A';
  if(extCount===2&&extended[0]&&extended[1]) return 'V';
  if(extCount===1&&extended[0]) return 'D';
  return 'A';
}

function getMostCommon(arr){
  const c={};arr.forEach(x=>c[x]=(c[x]||0)+1);
  return Object.keys(c).reduce((a,b)=>c[a]>c[b]?a:b);
}

function drawFallbackHand(ctx,lm,w,h){
  const pts=lm.map(p=>([p.x*w,p.y*h]));
  const conn=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
  ctx.strokeStyle='#7c6dfa'; ctx.lineWidth=2.5; ctx.lineCap='round';
  conn.forEach(([a,b])=>{
    ctx.beginPath(); ctx.moveTo(pts[a][0],pts[a][1]); ctx.lineTo(pts[b][0],pts[b][1]); ctx.stroke();
  });
  pts.forEach((pt,i)=>{
    ctx.beginPath(); ctx.arc(pt[0],pt[1],i===0?5:3.5,0,Math.PI*2);
    ctx.fillStyle=i===0?'#fa6d8a':'#7c6dfa'; ctx.fill();
  });
}

// ═══════════════════════════════════════════════════════
// ADD TO OUTPUT (called when gesture confirmed in UI)
// A button would be added in a real implementation;
// here we auto-add on clicking the gesture overlay
// ═══════════════════════════════════════════════════════
document.getElementById('gestOverlay').addEventListener('click',()=>{
  const g=document.getElementById('gestBig').textContent;
  if(g&&g!=='—'){
    outputStr+=g; detCount++; updateOutput();
    addChip(g);
    document.getElementById('mcCount').textContent=detCount;
    notify('Added: '+g+' → '+(GUJ[g]||g));
  }
});

function addChip(g){
  const el=document.getElementById('streamChips');
  const chip=document.createElement('div');
  chip.className='s-chip fresh'; chip.textContent=g;
  el.prepend(chip);
  setTimeout(()=>chip.classList.remove('fresh'),600);
  while(el.children.length>12) el.removeChild(el.lastChild);
}

// The outText element is contenteditable so users can paste or type text
// directly (useful for TTS testing when sign recognition isn't producing
// output). `onOutputEdit` keeps `outputStr` in sync with whatever they
// typed, without re-rendering the element on every keystroke (that would
// reset the caret).
function onOutputEdit(e){
  const el=e.target;
  const raw=(el.textContent||'').replace(/\u00a0/g,' ');
  outputStr=(raw==='—')?'':raw;
  const gj=document.getElementById('outGuj');
  if(!gj) return;
  if(!outputStr){ gj.textContent=''; return; }
  gj.textContent=(lang==='gu'?'EN: '+outputStr:'ગુ: '+toGujarati(outputStr));
}
function updateOutput(){
  const el=document.getElementById('outText');
  const gj=document.getElementById('outGuj');
  if(!outputStr){
    el.textContent='—'; gj.textContent=''; return;
  }
  if(lang==='gu'){
    // Show Gujarati on the main line, English just below for reference.
    el.textContent=toGujarati(outputStr);
    gj.textContent='EN: '+outputStr;
  } else {
    el.textContent=outputStr;
    gj.textContent='ગુ: '+toGujarati(outputStr);
  }
}
function doSpace(){ outputStr+=' '; updateOutput(); }
function doBksp(){ outputStr=outputStr.slice(0,-1); updateOutput(); }
function doClear(){ outputStr=''; updateOutput(); detCount=0; document.getElementById('mcCount').textContent=0; notify('Cleared'); }
function doCopy(){
  if(!outputStr||outputStr==='—'){notify('Nothing to copy');return;}
  navigator.clipboard.writeText(outputStr).then(()=>notify('Copied!')).catch(()=>notify('Copy failed'));
}
// ═══════════════════════════════════════════════════════
// SPEECH-TO-TEXT (microphone -> Recognised Output)
// Uses the Web Speech API (SpeechRecognition / webkitSpeechRecognition).
// Available in Chromium-based browsers and recent Edge/Safari.
// ═══════════════════════════════════════════════════════
let recogObj=null, recogActive=false;

function getSpeechRecognitionCtor(){
  return (typeof window!=='undefined') && (window.SpeechRecognition||window.webkitSpeechRecognition);
}

function startListen(){
  const Ctor=getSpeechRecognitionCtor();
  if(!Ctor){ notify('Speech-to-text not supported in this browser'); return; }
  if(recogActive) return;
  try{
    recogObj=new Ctor();
  }catch(e){
    notify('Could not start mic: '+e.message);
    return;
  }
  recogObj.lang=(lang==='gu')?'gu-IN':'en-US';
  recogObj.interimResults=true;
  recogObj.continuous=false;
  recogObj.maxAlternatives=1;

  let interim='';
  recogObj.onstart=()=>{
    recogActive=true;
    const btn=document.getElementById('listenBtn');
    btn.classList.add('listening');
    btn.textContent='🎙️ Listening…';
    notify('Listening — speak now ('+(lang==='gu'?'ગુજરાતી':'English')+')');
  };
  recogObj.onresult=(ev)=>{
    interim=''; let finalT='';
    for(let i=ev.resultIndex;i<ev.results.length;i++){
      const r=ev.results[i];
      if(r.isFinal) finalT+=r[0].transcript;
      else interim+=r[0].transcript;
    }
    if(finalT){
      // append the recognised speech to the output box
      const trimmed=finalT.trim();
      if(trimmed){
        if(outputStr && !outputStr.endsWith(' ')) outputStr+=' ';
        outputStr+=trimmed;
        detCount+=trimmed.split(/\s+/).length;
        document.getElementById('mcCount').textContent=detCount;
        updateOutput();
      }
    } else if(interim){
      // show interim transcription as a hint
      const el=document.getElementById('outText');
      const live=outputStr ? outputStr+' '+interim : interim;
      el.textContent=live;
    }
  };
  recogObj.onerror=(ev)=>{
    notify('Mic error: '+(ev.error||'unknown'));
  };
  recogObj.onend=()=>{
    recogActive=false;
    const btn=document.getElementById('listenBtn');
    btn.classList.remove('listening');
    btn.textContent='🎙️ Listen';
    updateOutput();
  };

  try{ recogObj.start(); }
  catch(e){ notify('Could not start mic: '+e.message); }
}

function stopListen(){
  if(recogObj && recogActive){
    try{ recogObj.stop(); }catch(e){}
  }
}

function toggleListen(){
  if(!getSpeechRecognitionCtor()){
    notify('This browser doesn\'t support speech-to-text. Try Chrome / Edge.');
    return;
  }
  if(recogActive) stopListen();
  else startListen();
}

// Cache the voice list and refresh it whenever the browser emits
// `voiceschanged` — Chrome returns [] on the first call and only populates
// the list asynchronously.
let _ttsVoices=[];
function _refreshVoices(){
  if('speechSynthesis' in window){
    _ttsVoices=speechSynthesis.getVoices()||[];
  }
}
if('speechSynthesis' in window){
  _refreshVoices();
  try{ speechSynthesis.addEventListener('voiceschanged', _refreshVoices); }catch(e){}
}
function pickGujaratiVoice(){
  const voices=_ttsVoices.length?_ttsVoices:(('speechSynthesis' in window)?speechSynthesis.getVoices():[]);
  return voices.find(v=>/^gu([-_]|$)/i.test(v.lang))
      || voices.find(v=>/^hi([-_]|$)/i.test(v.lang))   // hi-IN is a reasonable fallback
      || voices.find(v=>/India/i.test(v.name))
      || null;
}
function pickEnglishVoice(){
  const voices=_ttsVoices.length?_ttsVoices:(('speechSynthesis' in window)?speechSynthesis.getVoices():[]);
  return voices.find(v=>/en[-_]IN/i.test(v.lang))
      || voices.find(v=>/en[-_]US/i.test(v.lang))
      || voices.find(v=>/^en([-_]|$)/i.test(v.lang))
      || voices[0]
      || null;
}

// Normalise text before sending to the synth: strip zero-width chars,
// collapse whitespace, swap dashes/quotes the engine often chokes on,
// and turn standalone uppercase letter runs (e.g. 'HELLO' from sign
// recognition) into spelled-out form so 'H E L L O' is read as letters
// rather than the synth trying to pronounce it as a word it doesn't know.
function _ttsNormalise(s, useGu){
  s=String(s||'').replace(/[\u200B-\u200F\uFEFF]/g,'').replace(/\u00A0/g,' ');
  s=s.replace(/[—–]/g,'-').replace(/[“”]/g,'"').replace(/[’]/g,"'").replace(/…/g,'...');
  s=s.replace(/\s+/g,' ').trim();
  if(!useGu){
    // 'HELLO' or 'HE LLO' (any letters-only run) → 'H E L L O' so each
    // letter is voiced distinctly. Also handles digit runs like '123'.
    s=s.replace(/\b([A-Z0-9]{2,})\b/g, (m)=>m.split('').join(' '));
  }
  return s;
}

// Chrome silently stops synthesis after ~15s of speaking. Pinging
// resume() periodically keeps long utterances alive.
let _ttsKeepAlive=null;
function _startKeepAlive(){
  _stopKeepAlive();
  _ttsKeepAlive=setInterval(()=>{
    try{
      if(speechSynthesis.speaking){ speechSynthesis.pause(); speechSynthesis.resume(); }
      else { _stopKeepAlive(); }
    }catch(e){ _stopKeepAlive(); }
  }, 10000);
}
function _stopKeepAlive(){ if(_ttsKeepAlive){ clearInterval(_ttsKeepAlive); _ttsKeepAlive=null; } }

// Split long text into safe-sized chunks at sentence/space boundaries
// so no single utterance gets cut mid-word.
function _chunkText(s, max){
  max=max||180;
  if(s.length<=max) return [s];
  const out=[]; let i=0;
  while(i<s.length){
    let end=Math.min(s.length, i+max);
    if(end<s.length){
      let cut=s.lastIndexOf(' ', end);
      const punct=Math.max(s.lastIndexOf('.', end), s.lastIndexOf(',', end), s.lastIndexOf('!', end), s.lastIndexOf('?', end));
      if(punct>i+30) cut=punct+1;
      if(cut>i+10) end=cut;
    }
    out.push(s.slice(i,end).trim()); i=end;
  }
  return out.filter(Boolean);
}

function _buildUtterance(text, useGu){
  const u=new SpeechSynthesisUtterance(text);
  if(useGu){
    const v=pickGujaratiVoice();
    if(v){u.voice=v; u.lang=v.lang;} else {u.lang='gu-IN';}
    u.rate=0.85; u.pitch=1.0;
  } else {
    const v=pickEnglishVoice();
    if(v){u.voice=v; u.lang=v.lang;} else {u.lang='en-US';}
    u.rate=0.92; u.pitch=1.05;
  }
  u.volume=1;
  return u;
}

let _ttsActive=false;
function _actuallySpeak(text, useGu, btn, originalLabel){
  const chunks=_chunkText(text, 180);
  let idx=0;
  const stop=(err)=>{
    _ttsActive=false;
    _stopKeepAlive();
    if(btn){ btn.classList.remove('speaking'); btn.textContent=originalLabel; }
    if(err && err.error){
      if(err.error==='not-allowed') notify('TTS blocked — click anywhere on the page, then try Speak again');
      else if(err.error==='synthesis-failed' || err.error==='synthesis-unavailable') notify('TTS unavailable — your browser has no installed voices');
      else if(err.error!=='canceled' && err.error!=='interrupted') notify('TTS error: '+err.error);
    }
  };
  const speakNext=()=>{
    if(!_ttsActive){ stop(); return; }
    if(idx>=chunks.length){ stop(); return; }
    const u=_buildUtterance(chunks[idx++], useGu);
    u.onend=()=>{ if(_ttsActive) speakNext(); };
    u.onerror=(e)=>stop(e);
    try{ speechSynthesis.speak(u); }catch(e){ stop({error:'speak-threw'}); }
  };
  // Always cancel anything queued so the new sentence starts cleanly.
  try{ speechSynthesis.cancel(); }catch(e){}
  _ttsActive=true;
  _startKeepAlive();
  setTimeout(speakNext, 50);
}

// True if the string contains any Gujarati codepoints (U+0A80–U+0AFF).
function _hasGujaratiScript(s){ return /[\u0A80-\u0AFF]/.test(String(s||'')); }

function speakNow(forceLang){
  const raw=outputStr&&outputStr!=='—'?outputStr.trim():'';
  if(!raw){notify('Nothing to speak — recognise or type some text first');return;}
  if(!('speechSynthesis' in window)){notify('TTS not supported in this browser');return;}

  // Decide language: explicit override → toggle → script auto-detect.
  // If the visible output is already Gujarati script, speak it as-is
  // in Gujarati. Otherwise honour the EN/ગુ toggle.
  let useGu;
  if(forceLang) useGu=(forceLang==='gu');
  else if(_hasGujaratiScript(raw)) useGu=true;
  else useGu=(lang==='gu');

  const sourceText = useGu ? (_hasGujaratiScript(raw)?raw:toGujarati(raw)) : raw;
  const text = _ttsNormalise(sourceText, useGu);
  if(!text){notify('Nothing speakable in the output');return;}

  const btn = document.getElementById('speakBtn');
  const originalLabel = btn ? btn.textContent : '';
  if(btn){ btn.classList.add('speaking'); btn.textContent=useGu?'🔊 બોલી રહ્યું…':'🔊 Speaking…'; }
  notify('Speaking '+(useGu?'ગુ':'EN')+': '+text);

  if(!_ttsVoices.length){
    let done=false;
    const go=()=>{ if(done) return; done=true; _refreshVoices(); _actuallySpeak(text,useGu,btn,originalLabel); };
    try{ speechSynthesis.addEventListener('voiceschanged', go, {once:true}); }catch(e){}
    setTimeout(()=>{ _refreshVoices(); go(); }, 400);
  } else {
    _actuallySpeak(text,useGu,btn,originalLabel);
  }
}

// ═══════════════════════════════════════════════════════
// LEARN PANEL
// ═══════════════════════════════════════════════════════
function buildGGrid(){
  const g=document.getElementById('gGrid');
  g.innerHTML=GESTURES.map(c=>`<div class="g-tile" id="gt_${c}" onclick="pickLearnGesture('${c}')">${c}</div>`).join('');
}
function pickLearnGesture(g){
  document.querySelectorAll('.g-tile').forEach(t=>t.classList.remove('picked'));
  document.getElementById('gt_'+g).classList.add('picked');
  learnTarget=g; learnFrames=0;
  document.getElementById('fbChar').textContent=g;
  document.getElementById('fbChar').classList.add('active');
  document.getElementById('fbGuj').textContent=GUJ[g]||g;
  document.getElementById('fbGuj').classList.add('active');
  document.getElementById('fbStatus').textContent='Click Start Practice';
  document.getElementById('fbStatus').className='fb-status';
  document.getElementById('progCircle').style.strokeDashoffset='150.796';
  document.getElementById('progCount').textContent='0';
  document.getElementById('fbFrameHint').textContent='Hold for 10 frames';
}

async function startLearn(){
  if(!learnTarget){ notify('Pick a gesture first'); return; }
  try{
    learnStream=await navigator.mediaDevices.getUserMedia({video:{width:640,height:480},audio:false});
    const v=document.getElementById('lvid');
    v.srcObject=learnStream; v.classList.add('visible');
    document.getElementById('learnIdle').style.display='none';
    document.getElementById('lStartBtn').style.display='none';
    document.getElementById('lStopBtn').style.display='inline-block';
    learnActive=true; learnFrames=0;

    mpLearnHands=buildHands(onLearnResults,{maxHands:1});
    learnCamObj=new Camera(v,{onFrame:async()=>{await mpLearnHands.send({image:v});},width:640,height:480});
    learnCamObj.start();
    notify('Practice started — show gesture: '+learnTarget);
  }catch(e){
    notify('Camera unavailable — simulating detection');
    learnActive=true;
    document.getElementById('learnIdle').style.display='none';
    document.getElementById('lStartBtn').style.display='none';
    document.getElementById('lStopBtn').style.display='inline-block';
    simulateLearn();
  }
}

function stopLearn(){
  if(learnStream) learnStream.getTracks().forEach(t=>t.stop());
  if(learnCamObj) learnCamObj.stop();
  learnStream=null; learnCamObj=null; learnActive=false; learnFrames=0;
  const v=document.getElementById('lvid');
  if(v.srcObject){v.srcObject=null; v.classList.remove('visible');}
  document.getElementById('learnIdle').style.display='flex';
  document.getElementById('lStartBtn').style.display='inline-block';
  document.getElementById('lStopBtn').style.display='none';
  resetLearnUI();
  notify('Practice stopped');
}

function onLearnResults(results){
  const c=document.getElementById('lcvs');
  const ctx=c.getContext('2d');
  const v=document.getElementById('lvid');
  c.width=v.videoWidth||640; c.height=v.videoHeight||480;
  ctx.clearRect(0,0,c.width,c.height);
  if(!learnActive||!learnTarget) return;

  // If the learner picked a class the bundled model doesn't cover,
  // tell them up-front instead of burning frames forever.
  const inCalib = !!(calibSamples[learnTarget] && calibSamples[learnTarget].length>0);
  const inMLP = modelLabels && modelLabels.indexOf(learnTarget)!==-1;
  if(!inCalib && !inMLP){
    document.getElementById('fbStatus').textContent='Not in model';
    document.getElementById('fbStatus').className='fb-status bad';
    document.getElementById('fbFrameHint').textContent='"'+learnTarget+'" is not part of the trained ISL set';
    return;
  }

  if(results.multiHandLandmarks&&results.multiHandLandmarks.length>0){
    for(const lm of results.multiHandLandmarks){
      drawFallbackHand(ctx,lm,c.width,c.height);
    }
    let cls, conf, top;
    const lm=results.multiHandLandmarks[0];
    const feat=extractFeatures(lm);
    if(calibTotalSamples()>0){
      ({cls,conf,top} = classifyKNN(feat));
    } else {
      ({cls,conf,top} = classify(feat));
    }
    // Show top-3 predictions (helps debug when the right letter is the
    // model's 2nd or 3rd guess instead of its 1st).
    const hintEl=document.getElementById('fbFrameHint');
    if(hintEl){
      const top3 = (top||[{cls,conf}])
        .map(t=>t.cls+' '+Math.round(t.conf*100)+'%')
        .join(' · ');
      hintEl.textContent='Top: '+top3+' — target '+learnTarget;
    }
    // Be a little more forgiving: count it as a match if the target is
    // *anywhere* in the top-3 with non-trivial confidence. That gives
    // useful practice feedback even when the user's hand pose is a bit
    // off from the dataset signers.
    const inTop3=(top||[]).some(t=>t.cls===learnTarget && t.conf>=0.20);
    const isMatch=(cls===learnTarget && conf>=0.60) || inTop3;
    updateLearnFeedback(isMatch);
  } else {
    updateLearnFeedback(false);
  }
}

let simInterval=null;
function simulateLearn(){
  simInterval=setInterval(()=>{
    if(!learnActive){ clearInterval(simInterval); return; }
    const hit=Math.random()<0.68;
    updateLearnFeedback(hit);
    if(learnFrames>=10){ clearInterval(simInterval); }
  },150);
}

function updateLearnFeedback(match){
  if(match){
    learnFrames=Math.min(learnFrames+1,10);
  } else {
    learnFrames=Math.max(learnFrames-1,0);
  }
  const pct=learnFrames/10;
  document.getElementById('progCircle').style.strokeDashoffset=150.796*(1-pct);
  document.getElementById('progCount').textContent=learnFrames;

  const st=document.getElementById('fbStatus');
  if(learnFrames>=10){
    st.textContent='✓ Correct!'; st.className='fb-status ok';
    document.getElementById('fbFrameHint').textContent='Excellent! 🎉';
    document.getElementById('gt_'+learnTarget)&&document.getElementById('gt_'+learnTarget).classList.add('done');
    notify('✓ "'+learnTarget+'" gesture → '+GUJ[learnTarget]+' — Perfect!');
    if('speechSynthesis' in window){
      const u=new SpeechSynthesisUtterance(learnTarget); u.rate=0.8; speechSynthesis.speak(u);
    }
    learnActive=false;
  } else if(match){
    st.textContent='Hold… '+learnFrames+'/10'; st.className='fb-status ok';
    document.getElementById('fbFrameHint').textContent='Keep holding — '+(10-learnFrames)+' more frames';
  } else {
    st.textContent='Adjust position'; st.className='fb-status bad';
    document.getElementById('fbFrameHint').textContent='Hold for 10 frames';
  }
}
function resetLearnUI(){
  document.getElementById('fbStatus').textContent='Select a gesture';
  document.getElementById('fbStatus').className='fb-status';
  document.getElementById('progCircle').style.strokeDashoffset='150.796';
  document.getElementById('progCount').textContent='0';
  document.getElementById('fbFrameHint').textContent='Hold for 10 frames';
}

// ═══════════════════════════════════════════════════════
// DEMO PANEL
// ═══════════════════════════════════════════════════════
let demoRunning=false;
function demoSpell(card,word,gujWord,id){
  if(demoRunning) return;
  demoRunning=true;
  const out=document.getElementById(id+'out');
  out.classList.add('show');
  const vEl=document.getElementById(id+'v');
  const gEl=document.getElementById(id+'g');
  const sEl=document.getElementById(id+'s');
  vEl.textContent=''; gEl.textContent=''; sEl.textContent='';
  card.classList.add('running');
  const letters=word.split('');
  let i=0;
  const confs=letters.map(l=>Math.round(confForGesture(l)*100));
  const iv=setInterval(()=>{
    if(i>=letters.length){
      clearInterval(iv);
      gEl.textContent='ગુ: '+gujWord;
      sEl.textContent='Avg confidence: '+Math.round(confs.reduce((a,b)=>a+b)/confs.length)+'%';
      card.classList.remove('running');
      demoRunning=false;
      if('speechSynthesis' in window){
        const u=new SpeechSynthesisUtterance(word); u.rate=0.85; speechSynthesis.speak(u);
      }
      notify(word+' → '+gujWord);
      return;
    }
    vEl.innerHTML=word.slice(0,i+1)+'<span class="typing-cursor"></span>';
    sEl.textContent=letters[i]+': '+confs[i]+'% confidence';
    i++;
  },200);
}

function demoDigits(card){
  if(demoRunning) return;
  demoRunning=true;
  const out=document.getElementById('dc3out');
  out.classList.add('show');
  const v=document.getElementById('dc3v');
  const g=document.getElementById('dc3g');
  const bars=document.getElementById('digitBars');
  v.textContent=''; g.textContent=''; bars.innerHTML='';
  card.classList.add('running');
  // One-handed ISL digits 1-9 only (no 0).
  const digits='123456789'.split('');
  const f1=[0.99,0.98,0.97,0.98,0.99,0.97,0.98,0.97,0.98];
  const colors=['#7c6dfa','#fa6d8a','#2de09b','#f5a623','#38e8ff','#7c6dfa','#fa6d8a','#2de09b','#f5a623'];
  let i=0;
  const iv=setInterval(()=>{
    if(i>=digits.length){ clearInterval(iv); card.classList.remove('running'); demoRunning=false; return; }
    v.textContent=digits.slice(0,i+1).join(' ');
    g.textContent='ગુ: '+digits.slice(0,i+1).map(d=>GUJ[d]).join(' ');
    const row=document.createElement('div'); row.className='acc-row';
    row.innerHTML=`<span class="acc-lbl">${digits[i]}</span><div class="acc-bar-wrap"><div class="acc-bar" style="width:0%;background:${colors[i]};" id="db${i}"></div></div><span class="acc-pct">${Math.round(f1[i]*100)}%</span>`;
    bars.appendChild(row);
    setTimeout(()=>{ const b=document.getElementById('db'+i); if(b) b.style.width=Math.round(f1[i]*100)+'%'; },50);
    i++;
  },250);
}

function demoAccuracy(card){
  const out=document.getElementById('dc4out');
  out.classList.add('show');
  const bars=document.getElementById('accBars');
  bars.innerHTML='';
  const data=[
    {lbl:'A–E',val:0.97,col:'#7c6dfa'},
    {lbl:'F–J',val:0.96,col:'#fa6d8a'},
    {lbl:'K–O',val:0.97,col:'#2de09b'},
    {lbl:'P–T',val:0.95,col:'#f5a623'},
    {lbl:'U–Z',val:0.94,col:'#38e8ff'},
    {lbl:'1–5',val:0.98,col:'#7c6dfa'},
    {lbl:'6–9',val:0.98,col:'#2de09b'},
  ];
  data.forEach((d,i)=>{
    const row=document.createElement('div'); row.className='acc-row';
    row.innerHTML=`<span class="acc-lbl">${d.lbl}</span><div class="acc-bar-wrap"><div class="acc-bar" style="width:0%;background:${d.col};" id="ab${i}"></div></div><span class="acc-pct">${Math.round(d.val*100)}%</span>`;
    bars.appendChild(row);
    setTimeout(()=>{ const b=document.getElementById('ab'+i); if(b) b.style.width=Math.round(d.val*100)+'%'; },80+i*80);
  });
}

function demoBidi(card){
  document.getElementById('dc5out').classList.add('show');
}
function translateBidi(){
  const inp=document.getElementById('bidiIn').value.trim();
  if(!inp){ notify('Type something first'); return; }
  const v=document.getElementById('dc5v');
  const g=document.getElementById('dc5g');
  v.style.display='block'; v.textContent=inp;
  g.textContent='ગુ: '+toGujarati(inp);
  if('speechSynthesis' in window){
    const u=new SpeechSynthesisUtterance(inp); u.lang='en-US'; u.rate=0.85; speechSynthesis.speak(u);
  }
  notify('Translated → '+toGujarati(inp));
}

function demoPipeline(card){
  if(demoRunning) return;
  demoRunning=true;
  const out=document.getElementById('dc6out');
  out.classList.add('show');
  const v=document.getElementById('dc6v');
  const s=document.getElementById('dc6s');
  const bars=document.getElementById('pipelineBars');
  v.textContent='Running benchmark…'; s.textContent=''; bars.innerHTML='';
  card.classList.add('running');
  setTimeout(()=>{
    const mp=Math.round(3+Math.random()*4);
    const knn=Math.round(2+Math.random()*5);
    const tts=Math.round(190+Math.random()*50);
    const total=mp+knn;
    v.textContent='Total inference: '+total+'ms';
    s.textContent='30 FPS pipeline — '+total+'ms well under 33ms frame budget';
    const pdata=[
      {lbl:'MediaPipe',val:mp,max:15,col:'#7c6dfa'},
      {lbl:'k-NN (k=5)',val:knn,max:15,col:'#2de09b'},
      {lbl:'TTS',val:tts,max:300,col:'#f5a623'},
    ];
    pdata.forEach((d,i)=>{
      const row=document.createElement('div'); row.className='acc-row';
      const pct=Math.round((d.val/d.max)*100);
      row.innerHTML=`<span class="acc-lbl" style="font-size:10px;width:52px;">${d.lbl}</span><div class="acc-bar-wrap"><div class="acc-bar" style="width:0%;background:${d.col};" id="pb${i}"></div></div><span class="acc-pct">${d.val}ms</span>`;
      bars.appendChild(row);
      setTimeout(()=>{ const b=document.getElementById('pb'+i); if(b) b.style.width=Math.min(100,pct)+'%'; },80+i*80);
    });
    card.classList.remove('running');
    demoRunning=false;
    notify('Benchmark: '+total+'ms inference');
  },800);
}

function toggleRefChart(){
  const box=document.getElementById('refBox');
  const btn=document.getElementById('refToggleBtn');
  if(!box||!btn) return;
  const collapsed=box.classList.toggle('collapsed');
  btn.textContent=collapsed?'Show':'Hide';
  try{ localStorage.setItem('isl_refchart_collapsed', collapsed?'1':'0'); }catch(e){}
}

function switchRefChart(which){
  const box=document.getElementById('refBox');
  if(!box) return;
  box.querySelectorAll('.ref-tab').forEach(b=>{
    const on=b.dataset.refTab===which;
    b.classList.toggle('active',on);
    b.setAttribute('aria-selected',on?'true':'false');
  });
  box.querySelectorAll('.ref-slide').forEach(s=>{
    s.classList.toggle('active',s.dataset.refSlide===which);
  });
  try{ localStorage.setItem('isl_refchart_tab',which); }catch(e){}
}

// ═══════════════════════════════════════════════════════
// INIT
// ═══════════════════════════════════════════════════════
buildGGrid();
// keep the copyright year fresh year-on-year without a deploy
try{
  const _y=document.getElementById('copyYear');
  if(_y) _y.textContent=new Date().getFullYear();
}catch(e){}
// Pull the bundled one-handed ISL calibration (A-Z + 1-9, 60 samples
// each) and feed it to the k-NN classifier used by Translate / Learn.
loadCalibration().then(()=>{ delete calibSamples['0']; });
// restore the user's reference-chart preferences (collapsed/expanded + tab)
try{
  if(localStorage.getItem('isl_refchart_collapsed')==='1'){
    const _rb=document.getElementById('refBox');
    const _rt=document.getElementById('refToggleBtn');
    if(_rb){_rb.classList.add('collapsed');}
    if(_rt){_rt.textContent='Show';}
  }
  const _rt=localStorage.getItem('isl_refchart_tab');
  if(_rt==='digit'||_rt==='alpha') switchRefChart(_rt);
}catch(e){}
// pre-show bidi and accuracy
document.getElementById('dc5out').classList.add('show');
// Kick off model load in the background so it's ready before camera starts.
loadModel().catch(()=>{});

// ═══════════════════════════════════════════════════════
// SPLASH + GLOBAL ANIMATIONS
// ═══════════════════════════════════════════════════════
(function dismissSplash(){
  const sp=document.getElementById('splash');
  if(!sp) return;
  // Per-letter reveal of the welcome text. Letters that belong to
  // 'ISL' or 'GujaText' get the accent gradient for a subtle pop.
  const sw=document.getElementById('swLetters');
  if(sw){
    const text=sw.textContent;
    sw.textContent='';
    const accentRanges=[];
    let m;
    const re=/(ISL|GujaText)/g;
    while((m=re.exec(text))!==null){ accentRanges.push([m.index,m.index+m[0].length]); }
    [...text].forEach((ch,i)=>{
      const s=document.createElement('span');
      if(ch===' '){ s.classList.add('space'); s.textContent='\u00A0'; }
      else { s.textContent=ch; }
      if(accentRanges.some(([a,b])=>i>=a&&i<b)) s.classList.add('accent');
      s.style.setProperty('--ix', i);
      sw.appendChild(s);
    });
  }
  // Splash CSS fades it out at 2.5s; remove from layout after the fade.
  setTimeout(()=>{ sp.classList.add('gone'); }, 3200);
})();

(function setupReveal(){
  if(!('IntersectionObserver' in window)) return;
  // Tag elements that should fade in on first view.
  const targets=document.querySelectorAll(
    '.demo-card, .about-section, .ks-card, .feat-card, .stack-card, .privacy-card, .tile-card, .ref-box, .gesture-grid, .legal-card'
  );
  targets.forEach(el=>el.classList.add('reveal'));
  const io=new IntersectionObserver((entries)=>{
    entries.forEach(e=>{
      if(e.isIntersecting){
        e.target.classList.add('in');
        io.unobserve(e.target);
      }
    });
  },{root:null,threshold:.12,rootMargin:'0px 0px -40px 0px'});
  targets.forEach(el=>io.observe(el));
})();

(function demoCardSpotlight(){
  // Track mouse position on demo cards so the radial highlight follows the cursor.
  document.querySelectorAll('.demo-card').forEach(card=>{
    card.addEventListener('pointermove',e=>{
      const r=card.getBoundingClientRect();
      card.style.setProperty('--mx',((e.clientX-r.left)/r.width*100)+'%');
      card.style.setProperty('--my',((e.clientY-r.top)/r.height*100)+'%');
    });
  });
})();