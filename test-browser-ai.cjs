const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const path=require('node:path').join(__dirname,'docs')+'/';
const raw=fs.readFileSync(path+'browser-ai-worker.js','utf8');
(async()=>{
 let posted=[], modelLoads=0, calls=[];
 const tokenizer={apply_chat_template(msgs){return Array(Math.ceil(msgs.map(m=>m.content).join(' ').length/3)).fill(1)}};
 const gen=Object.assign(async(msgs,opt)=>{calls.push(msgs);opt.streamer.options.callback_function('hello');return [{generated_text:'hello'}]},{tokenizer});
 const context={self:{postMessage:m=>posted.push(m)},env:{backends:{onnx:{wasm:{}}}},pipeline:async(task,model,opt)=>{assert.equal(task,'text-generation');assert.equal(opt.dtype,'q8');assert.equal(opt.device,'wasm');modelLoads++;opt.progress_callback({status:'progress',file:'model_quantized.onnx',progress:25});return gen},TextStreamer:class {constructor(tokenizer,options){this.options=options}},Map,Number,String,Array,Math,Error};
 vm.createContext(context);
 vm.runInContext(raw.replace(/async function loadRuntime\(id\) \{[\s\S]*?\n\}/,'async function loadRuntime(){ runtime = {pipeline, env, TextStreamer}; return runtime; }'),context);
 await context.self.onmessage({data:{id:1,history:[{role:'user',content:'Old chat'}],prompt:'Hello',mode:'developer'}});
 assert.equal(posted.at(-1).type,'done'); assert.equal(posted.at(-1).text,'hello');assert.match(calls[0][0].content,/code/);
 assert.ok(posted.some(m=>m.type==='token'));assert.ok(posted.some(m=>m.type==='status'));
 await context.self.onmessage({data:{id:2,history:[{role:'user',content:'a'.repeat(4000)},{role:'assistant',content:'b'.repeat(4000)}],prompt:'Hi'}});
 assert.equal(modelLoads,1);assert.equal(calls[1].length,2);
 await context.self.onmessage({data:{id:3,prompt:'a'.repeat(4001)}});
 assert.equal(posted.at(-1).type,'error');
 let fake;
 class Worker {constructor(url,opts){assert.equal(opts.type,'module');fake=this;}postMessage(v){this.value=v;}terminate(){this.terminated=true;}}
 const c={window:{},Worker,WebAssembly,URL,location:{href:'https://thecrazy8.github.io/corpocrusherAI/'},setTimeout,clearTimeout,Error,Promise};
 vm.createContext(c);vm.runInContext(fs.readFileSync(path+'browser-ai.js','utf8'),c);
 let output='';const req=c.window.BrowserAI.generate({prompt:'hello',onToken:t=>output+=t});
 fake.onmessage({data:{id:fake.value.id,type:'token',text:'hey'}});fake.onmessage({data:{id:fake.value.id,type:'done',text:'hey'}});
 assert.equal(await req,'hey');assert.equal(output,'hey');
 const cancel=c.window.BrowserAI.generate({prompt:'again'});c.window.BrowserAI.stop();await assert.rejects(cancel,/stopped/);assert.equal(fake.terminated,true);
 console.log('PASS: worker mode, bounded history, generation, progress, stream, reuse, validation, cancellation');
})().catch(e=>{console.error(e);process.exitCode=1});
