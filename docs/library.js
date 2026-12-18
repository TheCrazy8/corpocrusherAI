'use strict';
const $=id=>document.getElementById(id), H=HubLibrary;
let db=null, account=null, model=null, dataset=null, preview=null, chunks=null, source='', modelActive=false;
let modelRows=[],datasetRows=[],epoch=0;
const message=(id,text)=>$(id).textContent=text;
const fail=e=>e?.message||String(e);
async function checked(p){const {data,error}=await p;if(error)throw error;return data}
function size(n){return Number.isFinite(n)?' · '+(n/1e6).toFixed(1)+' MB':''}
function setLink(id,url){$(id).href=url;}
function disableAuth(){ $('save-model').disabled=!account||modelActive;$('save-dataset').disabled=!account||!chunks; }
function makeButton(label,action){const b=document.createElement('button');b.type='button';b.className='secondary';b.textContent=label;b.onclick=action;return b}
function renderSaved(id,rows,label,type){
 const box=$(id);box.replaceChildren();
 if(!rows.length){const p=document.createElement('p');p.className='subtitle';p.textContent=account?'Nothing saved yet.':'Sign in to save items to your account.';box.append(p);return}
 for(const row of rows){const item=document.createElement('div');item.className='saved-item';
  const text=document.createElement('span');text.textContent=label(row);item.append(text,makeButton('Remove',async()=>{
   if(!account||!confirm('Remove this saved item from your account?'))return;
   const user=account.id;try {await checked(db.from(type).delete().eq('user_id',user).eq('slot',row.slot));await refresh()}catch(e){message(type==='model_library'?'model-status':'dataset-status',fail(e))}
  }));box.append(item)}
}
async function refresh(){
 const owner=account?.id,g=++epoch;
 if(!owner){modelRows=[];datasetRows=[];}
 else{
  const results=await Promise.all([checked(db.from('model_library').select('slot,repo,revision,dtype,device').order('slot')),checked(db.from('dataset_library').select('slot,title,source').order('slot'))]);
  if(g!==epoch||account?.id!==owner)return;
  [modelRows,datasetRows]=results;
 }
 renderSaved('saved-models',modelRows,m=>m.repo+' · '+m.dtype+' · '+m.device,'model_library');
 renderSaved('saved-datasets',datasetRows,d=>d.title,'dataset_library');
 disableAuth();
}
function selectModel(){
 if(!model)throw new Error('Find a public model first.');
 const opt=model.options.find(x=>x.dtype===$('model-format').value);
 if(!opt)throw new Error('Select a compatible ONNX weight format.');
 return {repo:model.repo,revision:model.revision,dtype:opt.dtype,device:$('model-device').value};
}
async function searchHub(kind){
 const statusId=kind+'-status', box=$(kind+'-matches'), button=$('search-'+kind);
 button.disabled=true;box.replaceChildren();message(statusId,'Searching Hugging Face…');
 try{
  const rows=await H.search(kind,$(kind+'-repo').value);
  for(const row of (Array.isArray(rows)?rows:[])){
   const id=row.id||row.modelId;if(typeof id!=='string')continue;
   box.append(makeButton(id,()=>{$(kind+'-repo').value=id;box.replaceChildren();$(kind+'-form').requestSubmit($('find-'+kind));}));
  }
  message(statusId,box.children.length?'Select a repository from the results.':'No results. Try another search.');
 }catch(e){message(statusId,fail(e))}
 finally{button.disabled=false}
}
$('search-model').onclick=()=>searchHub('model');
$('search-dataset').onclick=()=>searchHub('dataset');
$('model-form').onsubmit=async event=>{
 event.preventDefault();if(modelActive)return;
 const input=$('model-repo').value;
 const submit=event.submitter||$('find-model');submit.disabled=true;model=null;$('model-result').hidden=true;message('model-status','Looking up repository…');
 try{
  const repo=H.repoId(input), info=await H.modelInfo(repo);
  if(info.private||info.gated)message('model-status','Private or gated repository. Access and downloads require permission on Hugging Face.');
  const revision=/^[a-f0-9]{40}$/.test(info.sha)?info.sha:'main';
  const files=Array.isArray(info.siblings)?info.siblings.filter(x=>typeof x.rfilename==='string'):[];
  const options=H.modelOptions(files);
  model={repo,revision,files,options,accessible:!info.private&&!info.gated};
  message('model-title',info.id||repo);message('model-meta',[info.pipeline_tag||'Task unspecified','Revision '+revision.slice(0,10),files.length+' files'].join(' · '));
  setLink('model-page','https://huggingface.co/'+H.path(repo));
  $('model-files').replaceChildren(...files.map(f=>new Option(f.rfilename+size(f.size),f.rfilename)));
  $('download-file').hidden=!files.length;
  if(files.length)setLink('download-file',H.downloadLink(repo,revision,files[0].rfilename));
  $('model-format').replaceChildren(...options.map(o=>new Option(o.dtype+size(o.size),o.dtype)));
  $('chat-config').hidden=!options.length||!model.accessible;
  if(options.find(o=>o.dtype==='q8'))$('model-format').value='q8';
  $('model-result').hidden=false;
  if(model.accessible)message('model-status',options.length?'ONNX weights found. Choose a format and test compatibility.':'No recognized browser-generation ONNX weights. Individual files can still be downloaded.');
  disableAuth();
 }catch(e){message('model-status',fail(e))}
 finally{submit.disabled=false}
};
$('model-files').onchange=()=>{if(model)setLink('download-file',H.downloadLink(model.repo,model.revision,$('model-files').value))};
$('save-model').onclick=async()=>{
 try{if(!account)throw new Error('Sign in to save models.');const owner=account.id,m=selectModel();
  if(modelRows.some(x=>x.repo===m.repo&&x.revision===m.revision&&x.dtype===m.dtype&&x.device===m.device))throw new Error('This model preset is already saved.');
  await checked(db.from('model_library').insert({user_id:owner,slot:H.freeSlot(modelRows,32),...m}));await refresh();message('model-status','Saved. Return to chat and select this model.');
 }catch(e){message('model-status',fail(e))}
};
$('load-model').onclick=async()=>{
 try{const m=selectModel();
  modelActive=true;$('load-model').disabled=true;$('stop-model').hidden=false;$('model-format').disabled=true;$('model-device').disabled=true;disableAuth();
  const result=await BrowserAI.generate({selectedModel:m,prompt:'Name three colors.',onProgress:s=>message('model-status',s)});
  message('model-status','Test passed. Local reply: '+result);
 }catch(e){message('model-status',fail(e))}
 finally{modelActive=false;$('load-model').disabled=false;$('stop-model').hidden=true;$('model-format').disabled=false;$('model-device').disabled=false;disableAuth()}
};
$('stop-model').onclick=()=>BrowserAI.stop('Model test stopped.');
function showPreview(content,name,origin){
 chunks=content;source=origin; $('dataset-title').value=name.slice(0,180);
 message('preview-content',chunks.slice(0,4).join('\n\n---\n\n'));message('preview-summary',chunks.length+' text chunks prepared. Up to 100 chunks and ~88 KB per dataset are retained.');
 $('dataset-preview').hidden=false;disableAuth();
}
function clearPreview(){chunks=null;source='';$('dataset-preview').hidden=true;disableAuth()}
$('dataset-form').onsubmit=async event=>{
 event.preventDefault();const submit=event.submitter||$('find-dataset');submit.disabled=true;
 dataset=null;preview=null;clearPreview();$('dataset-result').hidden=true;$('dataset-columns').hidden=true;message('dataset-status','Looking up dataset splits…');
 try{
  const repo=H.repoId($('dataset-repo').value,'dataset'), info=await H.datasetSplits(repo);
  const splits=info.splits||[];if(!splits.length)throw new Error('No public viewer splits are available. Download the dataset on Hugging Face and import a text file.');
  dataset={repo,splits};$('dataset-split').replaceChildren(...splits.map((x,i)=>new Option(x.config+' / '+x.split,String(i))));
  setLink('dataset-page','https://huggingface.co/datasets/'+H.path(repo)+'/tree/main');$('dataset-result').hidden=false;message('dataset-status','Choose a split and a row range.');
 }catch(e){message('dataset-status',fail(e))}
 finally{submit.disabled=false}
};
$('preview-rows').onclick=async()=>{
 if(!dataset)return;const b=$('preview-rows');b.disabled=true;clearPreview();$('dataset-columns').hidden=true;message('dataset-status','Downloading public row sample…');
 try{
  const split=dataset.splits[Number($('dataset-split').value)], offset=Number($('dataset-offset').value),length=Number($('dataset-length').value);
  const info=await H.datasetRows(dataset.repo,split.config,split.split,offset,length);
  const features=(info.features||[]).map(x=>x.name).filter(x=>typeof x==='string'),rows=info.rows||[];
  if(!features.length||!rows.length)throw new Error('No rows found at that offset.');
  preview={rows,repo:dataset.repo,split,offset};
  $('columns').replaceChildren(...features.map(c=>new Option(c,c,false,true)));
  $('dataset-columns').hidden=false;message('dataset-status',rows.length+' rows received. Choose the columns to keep.');
  prepareRows();
 }catch(e){message('dataset-status',fail(e))}
 finally{b.disabled=false}
};
function prepareRows(){
 try{if(!preview)return;const selected=[...$('columns').selectedOptions].map(x=>x.value);if(!selected.length)throw new Error('Select at least one column.');
  const p=preview;showPreview(H.rowsToChunks(p.rows,selected),p.repo+' · '+p.split.config+'/'+p.split.split,'HF '+p.repo+' '+p.split.config+'/'+p.split.split+' offset '+p.offset);
 }catch(e){clearPreview();message('dataset-status',fail(e))}
}
$('prepare-rows').onclick=prepareRows;
$('preview-file').onclick=async()=>{
 try{const file=$('dataset-file').files[0];if(!file)throw new Error('Choose a local file first.');
  if(file.size>1000000)throw new Error('Choose a file smaller than 1 MB.');
  if(!/\.(txt|md|csv|json|jsonl)$/i.test(file.name))throw new Error('Unsupported file format.');
  clearPreview();const content=H.fileChunks(file.name,await file.text());showPreview(content,file.name,'Local file: '+file.name.slice(0,250));message('dataset-status','File preview ready. Review before saving to the cloud.');
 }catch(e){message('dataset-status',fail(e))}
};
$('save-dataset').onclick=async()=>{
 try{if(!account||!chunks)throw new Error('Sign in and prepare a dataset first.');
  const title=$('dataset-title').value.trim();if(!title)throw new Error('Enter a name for the dataset.');
  await checked(db.from('dataset_library').insert({user_id:account.id,slot:H.freeSlot(datasetRows,16),title:title.slice(0,180),source:source.slice(0,400),chunks}));
  await refresh();clearPreview();message('dataset-status','Dataset saved. Select it in browser chat under Knowledge.');
 }catch(e){message('dataset-status',fail(e))}
};
async function changeAccount(session){
 const id=session?.user?.id||null;
 if((account?.id||null)!==id){modelRows=[];datasetRows=[];clearPreview();BrowserAI.stop();}
 account=session?.user||null;
 message('library-account',account?'Signed in · library syncs to your account':'Browse and test without signing in. Return to chat to sign in and save your library.');
 try{await refresh()}catch(e){message('library-account','Could not load library: '+fail(e));disableAuth()}
}
(async()=>{disableAuth();try{
 db=window.supabase.createClient(MODULAR_CONFIG.supabaseUrl,MODULAR_CONFIG.supabaseKey);
 db.auth.onAuthStateChange((_event,s)=>setTimeout(()=>changeAccount(s),0));
 const {session}=await checked(db.auth.getSession());await changeAccount(session);
 }catch(e){message('library-account',fail(e))}
})();
