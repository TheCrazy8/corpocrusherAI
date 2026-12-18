'use strict';
const test=document.getElementById('test'), stop=document.getElementById('stop-test');
const status=document.getElementById('test-status'), output=document.getElementById('test-output');
test.onclick=async()=>{
  test.disabled=true;stop.disabled=false;output.textContent='';status.textContent='Starting…';
  try {
    const answer=await BrowserAI.generate({
      prompt:'Name three colors in a short sentence.',
      onProgress:message=>status.textContent=message,
      onToken:text=>output.textContent+=text
    });
    output.textContent=answer;
    status.textContent='Passed: the model generated a response locally.';
  }catch(e){status.textContent=e.message;}
  finally{test.disabled=false;stop.disabled=true;}
};
stop.onclick=()=>BrowserAI.stop('Test stopped.');
