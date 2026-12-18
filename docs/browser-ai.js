'use strict';
// The worker receives only conversation text, never authentication credentials.
window.BrowserAI = (() => {
  const model = Object.freeze({id:'smollm2-135m', label:'SmolLM2 135M · lightweight (~140 MB)',repo:'onnx-community/SmolLM2-135M-Instruct-ONNX-MHA',revision:'main',dtype:'q8',device:'wasm'});
  let worker = null, active = null, nextId = 0;
  function stop(reason = 'Generation stopped. No new messages were saved.') {
    if (worker) worker.terminate();
    worker = null;
    if (active) {
      const task = active;
      active = null;
      clearTimeout(task.timeout);
      task.reject(new Error(reason));
    }
  }
  function generate({history = [], prompt, mode = 'assistant', selectedModel = model, knowledge = '', preload = false, onProgress = () => {}, onToken = () => {}}) {
    if (active) return Promise.reject(new Error('A browser AI request is already running.'));
    if (typeof Worker !== 'function' || typeof WebAssembly !== 'object') {
      return Promise.reject(new Error('This browser does not support the AI runtime. Try an updated desktop or mobile browser.'));
    }
    return new Promise((resolve, reject) => {
      try {
        if (!worker) {
          worker = new Worker(new URL('browser-ai-worker.js?v=0.3.0', location.href), {type:'module'});
          worker.onmessage = ({data}) => {
            if (!active || data.id !== active.id) return;
            if (data.type === 'status') active.onProgress(data.message);
            else if (data.type === 'token') active.onToken(data.text);
            else if (data.type === 'done') {
              const task = active;
              active = null;
              clearTimeout(task.timeout);
              task.resolve(data.text);
            } else if (data.type === 'error') stop(data.message);
          };
          worker.onerror = event => {
            event.preventDefault();
            stop('Browser AI could not start.' + (event.message ? ' ' + event.message : ' The worker did not load. Check your connection and browser compatibility.'));
          };
          worker.onmessageerror = () => stop('Browser AI returned unreadable data. Please retry.');
        }
        const id = ++nextId;
        const timeout = setTimeout(() => stop('Browser AI timed out. Try a shorter prompt or a faster device.'), 600000);
        active = {id, resolve, reject, onProgress, onToken, timeout};
        worker.postMessage({id, history, prompt, mode,model:selectedModel,knowledge,preload});
      } catch (error) {
        if (active) stop('Browser AI could not start: ' + error.message);
        else { if (worker) worker.terminate(); worker = null; reject(error); }
      }
    });
  }
  return {model, generate, stop,load:(selectedModel,onProgress)=>generate({selectedModel,preload:true,onProgress})};
})();
