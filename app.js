'use strict';
const MODEL_URL = 'https://huggingface.co/Abhi542Dev/cropguard-models/resolve/main/cropguard.onnx';
const LABELS_URL = 'https://huggingface.co/Abhi542Dev/cropguard-models/resolve/main/classes.json';
const TEMPERATURE = 0.591;
const $ = id => document.getElementById(id);
let selectedFile = null;
let sessionPromise = null;
let labelsPromise = null;
let modelSession = null;
const statusText = $('statusText');
const analyzeBtn = $('analyzeBtn');
const input = $('imageInput');

function setStatus(text, ready=false){statusText.textContent=text;statusText.parentElement.classList.toggle('ready',ready);}
function readable(label){return String(label).replaceAll('___',' — ').replaceAll('_',' ').replaceAll(',','').replace(/\s+/g,' ').trim();}
function showError(message){$('errorBox').textContent=message;$('errorBox').classList.remove('hidden');}
function clearError(){$('errorBox').classList.add('hidden');$('errorBox').textContent='';}
function normalizeLabels(data){if(Array.isArray(data))return data;if(data&&typeof data==='object'){const v=data.classes||data.class_names||data.labels;if(Array.isArray(v))return v;return Object.keys(data).sort((a,b)=>Number(a)-Number(b)).map(k=>data[k]);}throw new Error('Could not read the model class labels.');}
async function loadLabels(){if(!labelsPromise){labelsPromise=fetch(LABELS_URL).then(r=>{if(!r.ok)throw new Error('Could not download class labels (HTTP '+r.status+'). Check internet and try again.');return r.json();}).then(normalizeLabels);}return labelsPromise;}
async function loadModel(onProgress){if(!sessionPromise){sessionPromise=(async()=>{if(!window.ort)throw new Error('ONNX Runtime Web did not load. Check internet access, then refresh the page.');ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';const response=await fetch(MODEL_URL);if(!response.ok)throw new Error('Model download failed (HTTP '+response.status+'). Refresh and try again.');const total=Number(response.headers.get('content-length'))||0;let bytes=0;const reader=response.body?.getReader();let modelBuffer;if(reader){const chunks=[];while(true){const {done,value}=await reader.read();if(done)break;chunks.push(value);bytes+=value.length;if(total)onProgress(Math.min(95,Math.round(bytes/total*95)),'Downloading model… '+(bytes/1048576).toFixed(1)+' MB / '+(total/1048576).toFixed(1)+' MB');}const merged=new Uint8Array(bytes);let offset=0;for(const c of chunks){merged.set(c,offset);offset+=c.length;}modelBuffer=merged.buffer;}else{modelBuffer=await response.arrayBuffer();}onProgress(97,'Initialising ONNX model…');const s=await ort.InferenceSession.create(modelBuffer,{executionProviders:['wasm'],graphOptimizationLevel:'all'});onProgress(100,'Model ready');return s;})();}return sessionPromise;}
function loadImage(file){return new Promise((resolve,reject)=>{const url=URL.createObjectURL(file);const img=new Image();img.onload=()=>{URL.revokeObjectURL(url);resolve(img);};img.onerror=()=>{URL.revokeObjectURL(url);reject(new Error('Could not decode that image. Try a JPG or PNG.'));};img.src=url;});}
function preprocess(img){const w=img.naturalWidth,h=img.naturalHeight;if(Math.min(w,h)<16)throw new Error('Image is too small. Choose a clearer photo.');const scale=256/Math.min(w,h);const nw=Math.round(w*scale),nh=Math.round(h*scale);const canvas=document.createElement('canvas');canvas.width=224;canvas.height=224;const ctx=canvas.getContext('2d',{willReadFrequently:true});const sx=Math.floor((nw-224)/2),sy=Math.floor((nh-224)/2);const resize=document.createElement('canvas');resize.width=nw;resize.height=nh;const rctx=resize.getContext('2d',{willReadFrequently:true});rctx.imageSmoothingEnabled=true;rctx.imageSmoothingQuality='high';rctx.drawImage(img,0,0,nw,nh);ctx.drawImage(resize,sx,sy,224,224,0,0,224,224);const rgba=ctx.getImageData(0,0,224,224).data;const out=new Float32Array(1*3*224*224);const mean=[.485,.456,.406],std=[.229,.224,.225];for(let i=0;i<224*224;i++){out[i]=(rgba[i*4]/255-mean[0])/std[0];out[224*224+i]=(rgba[i*4+1]/255-mean[1])/std[1];out[2*224*224+i]=(rgba[i*4+2]/255-mean[2])/std[2];}return out;}
function softmax(logits){const v=Array.from(logits,x=>Number(x)/TEMPERATURE);const max=Math.max(...v);const exps=v.map(x=>Math.exp(x-max));const sum=exps.reduce((a,b)=>a+b,0);return exps.map(x=>x/sum);}
function renderResults(results){
  const [label,score]=results[0];
  const rawLabel=String(label).toLowerCase();
  const isHealthy=rawLabel.includes('healthy');
  $('emptyState').classList.add('hidden');
  $('result').classList.remove('hidden');
  $('topLabel').textContent=readable(label);
  $('topScore').textContent=(score*100).toFixed(1)+'%';
  $('topBar').style.width=(score*100)+'%';

  // Add a clear status badge without requiring changes to index.html.
  const title=$('topLabel');
  let badge=$('plantStatus');
  if(!badge){
    badge=document.createElement('div');
    badge.id='plantStatus';
    badge.setAttribute('role','status');
    title.parentElement.insertBefore(badge,title);
  }
  badge.textContent=isHealthy?'LIKELY HEALTHY':'POSSIBLE DISEASE DETECTED';
  badge.style.display='inline-flex';
  badge.style.alignItems='center';
  badge.style.width='fit-content';
  badge.style.margin='0 0 12px 0';
  badge.style.padding='8px 12px';
  badge.style.borderRadius='999px';
  badge.style.fontWeight='800';
  badge.style.fontSize='12px'; 
  badge.style.letterSpacing='.06em';
  badge.style.border='1px solid '+(isHealthy?'#4ade80':'#fb923c');
  badge.style.background=isHealthy?'rgba(34,197,94,.12)':'rgba(249,115,22,.12)';
  badge.style.color=isHealthy?'#86efac':'#fdba74';
  $('caution').textContent=(score<.55?'Low model score: the model may be unsure. Retake a clear photo and ask an agricultural expert. ':'')+
    (isHealthy?'The model classified this image as a healthy leaf. This does not guarantee the whole plant is disease-free. ':'The model classified this image as a disease class. Check the plant and ask an agricultural expert before treatment. ')+
    'The score is model confidence, not a guarantee of field diagnosis.';
  const list=$('topList');
  list.innerHTML='';
  for(let i=0;i<results.length;i++){
    const [name,p]=results[i];
    const row=document.createElement('div');row.className='prediction';
    const head=document.createElement('div');head.className='prediction-head';
    const left=document.createElement('b');left.textContent=(i+1)+'. '+readable(name);
    const right=document.createElement('span');right.textContent=(p*100).toFixed(1)+'%';
    head.append(left,right);
    const track=document.createElement('div');track.className='track';
    const bar=document.createElement('div');bar.style.width=(p*100)+'%';
    track.append(bar);row.append(head,track);list.append(row);
  }
}
input.addEventListener('change',async()=>{clearError();selectedFile=input.files?.[0]||null;analyzeBtn.disabled=!selectedFile;$('result').classList.add('hidden');$('emptyState').classList.remove('hidden');if(!selectedFile){$('previewWrap').classList.add('hidden');return;}try{const img=await loadImage(selectedFile);$('preview').src=URL.createObjectURL(selectedFile);$('imageMeta').textContent=`${selectedFile.name} · ${img.naturalWidth} × ${img.naturalHeight}px`; $('previewWrap').classList.remove('hidden');}catch(e){showError(e.message);}});
analyzeBtn.addEventListener('click',async()=>{if(!selectedFile)return;clearError();analyzeBtn.disabled=true;$('progressWrap').classList.remove('hidden');$('progressBar').style.width='0%';$('progressPct').textContent='0%';$('progressLabel').textContent='Preparing image…';setStatus('LOADING MODEL');try{const img=await loadImage(selectedFile);const tensorData=preprocess(img);const [sess,classes]=await Promise.all([loadModel((p,t)=>{$('progressBar').style.width=p+'%';$('progressPct').textContent=p+'%';$('progressLabel').textContent=t;}),loadLabels()]);modelSession=sess;setStatus('MODEL READY',true);$('progressLabel').textContent='Running inference…';$('progressBar').style.width='98%';const inputInfo=sess.inputNames[0];const outputName=sess.outputNames.includes('logits')?'logits':sess.outputNames[0];const tensor=new ort.Tensor('float32',tensorData,[1,3,224,224]);const outputs=await sess.run({[inputInfo]:tensor});const raw=outputs[outputName].data;const probs=softmax(raw);if(classes.length!==probs.length)throw new Error(`Model produced ${probs.length} outputs, but ${classes.length} labels were loaded.`);const order=probs.map((p,i)=>({label:classes[i],score:p})).sort((a,b)=>b.score-a.score).slice(0,5).map(x=>[x.label,x.score]);renderResults(order);$('progressLabel').textContent='Analysis complete';$('progressPct').textContent='100%';$('progressBar').style.width='100%';}catch(e){console.error(e);setStatus('MODEL ERROR');showError((e&&e.message?e.message:String(e))+' If the model download is blocked on your network, try another permitted network or ask a school/device administrator.');}finally{analyzeBtn.disabled=!selectedFile;}});
setStatus('READY TO LOAD'); 
