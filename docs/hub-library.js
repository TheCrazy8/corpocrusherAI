'use strict';
// Public-only Hub requests. No Supabase JWT or Hugging Face secret is sent.
window.HubLibrary = (() => {
 const HUB='https://huggingface.co', VIEWER='https://datasets-server.huggingface.co';
 const MAX_BYTES=88000, MAX_ROWS=100, MAX_ROW=1200;
 const DTO={'model.onnx':'fp32','model_quantized.onnx':'q8','model_q4.onnx':'q4','model_q4f16.onnx':'q4f16','model_fp16.onnx':'fp16','model_bnb4.onnx':'bnb4','model_int8.onnx':'int8','model_uint8.onnx':'uint8'};
 function repoId(input,kind='model'){
  let value=String(input||'').trim();
  if(value.startsWith('https://')){
   const u=new URL(value);
   if(u.origin!==HUB||u.username||u.password)throw new Error('Use a Hugging Face repository ID or huggingface.co link.');
   let parts=u.pathname.split('/').filter(Boolean);
   if(kind==='dataset'&&parts[0]==='datasets')parts.shift();
   value=parts.slice(0,2).join('/');
  }
  if(value.length>200||! /^[A-Za-z0-9][A-Za-z0-9_.-]*(\/[A-Za-z0-9][A-Za-z0-9_.-]*)?$/.test(value)||value.includes('..'))throw new Error('Enter a valid Hugging Face repository ID, such as author/model.');
  return value;
 }
 function path(id){return id.split('/').map(encodeURIComponent).join('/')}
 async function json(url){
  const response=await fetch(url,{credentials:'omit',referrerPolicy:'no-referrer',signal:AbortSignal.timeout(45000)});
  if(!response.ok)throw new Error('Hugging Face returned '+response.status+'. Check the repository, visibility, dataset viewer, or rate limit.');
  const size=Number(response.headers.get('content-length')||0);if(size>12e6)throw new Error('The data preview is too large. Select fewer rows.');
  return response.json();
 }
 function search(kind,query){
  const term=String(query||'').trim();
  if(!term||term.length>100)throw new Error('Enter a short search term.');
  return json(HUB+'/api/'+(kind==='dataset'?'datasets':'models')+'?'+new URLSearchParams({search:term,limit:'15'}));
 }
 function modelInfo(input){return json(HUB+'/api/models/'+path(repoId(input))+'?blobs=true')}
 function datasetSplits(input){return json(VIEWER+'/splits?'+new URLSearchParams({dataset:repoId(input,'dataset')}))}
 function datasetRows(input,config,split,offset,length){
  if(!Number.isSafeInteger(offset)||offset<0||!Number.isInteger(length)||length<1||length>100)throw new Error('Use a nonnegative offset and 1–100 rows.');
  return json(VIEWER+'/rows?'+new URLSearchParams({dataset:repoId(input,'dataset'),config,split,offset,length}));
 }
 function modelOptions(files){
  return files.filter(x=>typeof x.rfilename==='string'&&x.rfilename.startsWith('onnx/')).map(x=>({dtype:DTO[x.rfilename.slice(5)],file:x.rfilename,size:x.size})).filter(x=>x.dtype);
 }
 function downloadLink(repo,revision,file){
  const pieces=String(file).split('/');
  if(pieces.some(p=>!p||p==='.'||p==='..'))throw new Error('Invalid file path.');
  if(!/^(main|[a-f0-9]{40})$/.test(revision))throw new Error('Invalid revision.');
  return HUB+'/'+path(repoId(repo))+'/resolve/'+revision+'/'+pieces.map(encodeURIComponent).join('/')+'?download=true';
 }
 function pack(chunks){
  let result=[];const enc=new TextEncoder();
  for(const x of chunks){
   if(result.length>=MAX_ROWS)break;
   const text=String(x||'').replace(/\u0000/g,'').trim().slice(0,MAX_ROW); if(!text)continue;
   if(enc.encode(JSON.stringify([...result,text])).length>MAX_BYTES)break;
   result.push(text);
  }
  if(!result.length)throw new Error('No usable text rows were found.');
  return result;
 }
 function valueText(v){
  if(typeof v==='string')return v;
  if(typeof v==='number'||typeof v==='boolean')return String(v);
  if(Array.isArray(v))return v.slice(0,12).map(valueText).filter(Boolean).join(' ');
  // Do not ingest binary/image/audio descriptors or arbitrary embedded URLs.
  if(v&&typeof v==='object'){
   if(v.src||v.bytes||v.path)return '';
   return Object.entries(v).slice(0,12).map(([k,val])=>valueText(val)?k+': '+valueText(val):'').filter(Boolean).join('\n');
  }
  return '';
 }
 function rowsToChunks(rows,columns){
  return pack(rows.map(item=>columns.map(col=>{const v=valueText(item.row?.[col]);return v?col+': '+v:''}).filter(Boolean).join('\n')));
 }
 function fileChunks(name,text){
  if(/\.jsonl$/i.test(name))return pack(text.split(/\r?\n/).filter(x=>x.trim()).map(x=>valueText(JSON.parse(x))));
  if(/\.json$/i.test(name)){const raw=JSON.parse(text);return pack((Array.isArray(raw)?raw:[raw]).map(valueText))}
  if(/\.csv$/i.test(name))return pack(text.split(/\r?\n/));
  return pack(text.match(/[\s\S]{1,1000}/g)||[]);
 }
 const tokens=t=>new Set((String(t).toLowerCase().match(/[\p{L}\p{N}]{3,}/gu)||[]).filter(v=>!['the','and','this','that','with','what','how','are','can','from','for','you','your','tell'].includes(v)));
 function retrieve(chunks,prompt){
  const q=tokens(prompt);if(!q.size)return '';
  const scored=chunks.filter(x=>typeof x==='string').map(x=>({x,s:[...tokens(x)].filter(t=>q.has(t)).length})).filter(r=>r.s>0).sort((a,b)=>b.s-a.s);
  return scored.slice(0,3).map(r=>r.x.slice(0,400)).join('\n---\n').slice(0,1000);
 }
 function freeSlot(rows,max){for(let i=1;i<=max;i++)if(!rows.some(r=>r.slot===i))return i;throw new Error('Your library is full. Remove an item first.')}
 return {repoId,path,search,modelInfo,modelOptions,downloadLink,datasetSplits,datasetRows,rowsToChunks,fileChunks,pack,retrieve,freeSlot};
})();
