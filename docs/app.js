'use strict';
const el=id=>document.getElementById(id);
const cfg=window.MODULAR_CONFIG;
let db, session=null, current=null, busy=false, generation=0, chats=[];
function status(msg=''){el('status').textContent=msg}
function authStatus(msg=''){el('auth-status').textContent=msg}
function fail(e){return e?.message||String(e)}
function buttonState(){el('send').disabled=busy||!current;el('new').disabled=busy;el('delete').disabled=busy||!current;el('refresh').disabled=busy;el('backend').disabled=busy;el('mode').disabled=busy;el('model').disabled=busy;el('signout').disabled=busy;for(const b of el('chats').children)b.disabled=busy}
async function checked(p){const {data,error}=await p;if(error)throw error;return data}
function isStorageDemo(){return cfg.backends[el('backend').value]===null}
function backend(){return cfg.backends[el('backend').value].replace(/\/$/,'')}
async function api(path,body){
 const s=await checked(db.auth.getSession());
 if(!s.session)throw new Error('Sign in again.');
 const opt={headers:{Authorization:'Bearer '+s.session.access_token}};
 if(body){opt.method='POST';opt.headers['Content-Type']='application/json';opt.body=JSON.stringify(body)}
 const res=await fetch(backend()+path,{...opt,redirect:'error'});
 let data;try{data=await res.json()}catch{throw new Error('Invalid backend response')}
 if(!res.ok)throw new Error(typeof data.detail==='string'?data.detail:'Backend error '+res.status);
 return data;
}
async function loadModels(){
 const before=el('backend').value;el('connection').textContent='Connecting…';
 el('model').replaceChildren(new Option('Demo (no AI)','demo'));
 if(isStorageDemo()){el('connection').textContent='Cloud storage test — no AI model connected';return;}
 try{const r=await api('/v1/models');if(before!==el('backend').value||!session)return;
 el('model').replaceChildren(...r.models.map(m=>new Option(m.label+(m.remote?' · remote':''),m.id)));
 el('connection').textContent='Backend connected';}
 catch(e){if(before===el('backend').value)el('connection').textContent='Backend unavailable: '+fail(e)}
}
async function listChats(){
 const g=generation;
 const data=await checked(db.from('conversations').select('id,title,created_at').order('created_at',{ascending:false}));
 if(g!==generation||!session)return;
 chats=data; el('chats').replaceChildren();
 for(const chat of chats){
  const b=document.createElement('button');b.textContent=chat.title;b.className=chat.id===current?'active':'';
  b.onclick=()=>select(chat.id).catch(e=>status(fail(e)));el('chats').append(b);
 }
 buttonState();
}
function message(m){const box=document.createElement('article');box.className='message '+(m.role==='user'?'user':'assistant');
 const caption=document.createElement('small');caption.textContent=m.role==='user'?'You':m.models?.includes('storage-demo')?'Cloud storage test':'AI'+(m.models?.length?' · '+m.models.join(' → '):'');
 const body=document.createElement('div');body.className='body';body.textContent=m.content;box.append(caption,body);el('messages').append(box);}
function empty(s='Start a conversation to begin.'){const div=document.createElement('div');div.className='welcome';div.textContent=s;el('messages').replaceChildren(div)}
async function select(id){
 if(busy)return;current=id;buttonState();const g=++generation;el('chat-title').textContent=chats.find(c=>c.id===id)?.title||'Conversation';
 const data=await checked(db.from('messages').select('id,role,content,models').eq('conversation_id',id).order('id',{ascending:false}).limit(200));
 if(g!==generation||current!==id||!session)return;
 el('messages').replaceChildren();for(const m of data.reverse())message(m);
 if(!data.length)empty('Send the first message.');el('messages').scrollTop=el('messages').scrollHeight;
 for(const b of el('chats').children)b.classList.remove('active');
 await listChats();status();
}
async function begin(s){
 const was=session?.user.id;session=s;
 el('auth').hidden=!!session;el('workspace').hidden=!session;
 if(!session){generation++;current=null;chats=[];el('chats').replaceChildren();empty();return}
 if(was===session.user.id)return;
 current=null;generation++;el('account').textContent=session.user.email||'Signed in';buttonState();
 try{await listChats();if(chats.length)await select(chats[0].id);await loadModels()}catch(e){status(fail(e))}
}
async function createChat(){
 const name=window.prompt('Conversation name','New conversation');if(!name?.trim())return;
 const row=await checked(db.from('conversations').insert({title:name.trim().slice(0,100)}).select('id').single());
 await listChats();await select(row.id);
}
async function send(event){
 event.preventDefault();if(busy||!current)return;
 const prompt=el('prompt').value.trim();if(!prompt)return;
 const id=current;busy=true;buttonState();status('Processing your message…');
 try{
 if(isStorageDemo()){
  const base={conversation_id:id,user_id:session.user.id};
  await checked(db.from('messages').insert([
    {...base,role:'user',content:prompt,models:[]},
    {...base,role:'assistant',content:'Cloud storage is connected. Your message and this test response are saved to your account. Choose a configured Python backend for generated AI replies.',models:['storage-demo']}
  ]));
 }else{await api('/v1/chat',{conversation_id:id,prompt,mode:el('mode').value,model:el('model').value});}
 el('prompt').value='';busy=false;await select(id);status('Saved to your account.')}
 catch(e){status(fail(e)+' — refresh before retrying if the request may have completed.')}
 finally{busy=false;buttonState()}
}
async function init(){
 try{
  if(!cfg||cfg.supabaseUrl.includes('YOUR_PROJECT')||cfg.supabaseKey.includes('REPLACE'))throw new Error('Setup required: edit docs/config.js and apply sql/setup.sql. See README.md.');
  if(!window.supabase)throw new Error('Authentication library could not load.');
  db=window.supabase.createClient(cfg.supabaseUrl,cfg.supabaseKey);
  for(const name of Object.keys(cfg.backends))el('backend').append(new Option(name,name));
  el('auth-form').onsubmit=async e=>{e.preventDefault();try{await checked(db.auth.signInWithPassword({email:el('email').value,password:el('password').value}));authStatus()}catch(e){authStatus(fail(e))}};
  el('signup').onclick=async()=>{if(!el('auth-form').reportValidity())return;try{
   await checked(db.auth.signUp({email:el('email').value,password:el('password').value,options:{emailRedirectTo:location.origin+location.pathname}}));authStatus('Account created. Check your email if confirmation is required.')}catch(e){authStatus(fail(e))}};
  el('new').onclick=()=>createChat().catch(e=>status(fail(e)));
  el('signout').onclick=()=>checked(db.auth.signOut()).catch(e=>status(fail(e)));
  el('backend').onchange=()=>loadModels();
  el('refresh').onclick=()=>current?select(current).catch(e=>status(fail(e))):listChats().catch(e=>status(fail(e)));
  el('delete').onclick=async()=>{if(!current||!confirm('Permanently delete this conversation and its messages?'))return;try{await checked(db.from('conversations').delete().eq('id',current));current=null;generation++;empty();el('chat-title').textContent='Your workspace';await listChats();status('Conversation deleted.')}catch(e){status(fail(e))}};
  el('composer').onsubmit=send;
  db.auth.onAuthStateChange((_event,s)=>{setTimeout(()=>begin(s),0)});
  const result=await checked(db.auth.getSession());await begin(result.session);
 }catch(e){el('setup').hidden=false;el('setup').textContent=fail(e);for(const b of el('auth-form').querySelectorAll('button,input'))b.disabled=true}
}
init();
