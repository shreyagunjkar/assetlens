import {spawn} from 'node:child_process';
import {writeFileSync,openSync} from 'node:fs';
if(process.argv.includes('--inspect')){
 const tabs=await(await fetch('http://127.0.0.1:9228/json/list')).json();
 const socket=new WebSocket(tabs.find(t=>t.type==='page').webSocketDebuggerUrl);
 await new Promise(r=>socket.onopen=r);
 socket.send(JSON.stringify({id:1,method:'Runtime.evaluate',params:{expression:`JSON.stringify({url:location.origin+location.pathname,title:document.title,body:document.body?.textContent.slice(-1600),text:document.body?.innerText,inputs:document.querySelectorAll('input').length})`,returnByValue:true}}));
 await new Promise(resolve=>{socket.onmessage=e=>{const r=JSON.parse(e.data);if(r.id===1){console.log(r.result?.result?.value);socket.close();resolve()}}});
 process.exit(0);
}
const url=process.argv[2]||'https://shreyagunjkar-assetlens-demo-wyyro0.streamlit.app/';
const log=openSync('results/browser.log','w');
const chrome=spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',['--headless','--disable-gpu','--no-first-run','--no-default-browser-check','--remote-debugging-port=9228','--user-data-dir=/private/tmp/assetlens-chrome','about:blank'],{stdio:['ignore',log,log]});
let ws;
const pause=ms=>new Promise(r=>setTimeout(r,ms));
try {
 let tabs;
 for(let i=0;i<100;i++){try{tabs=await (await fetch('http://127.0.0.1:9228/json/list')).json();break;}catch{await pause(100)}}
 if(!tabs)throw Error('Chrome did not start');
 ws=new WebSocket(tabs.find(t=>t.type==='page').webSocketDebuggerUrl);
 await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject});
 let seq=0;const waiting=new Map();
 ws.onmessage=e=>{const r=JSON.parse(e.data);if(r.id&&waiting.has(r.id)){const {resolve,reject}=waiting.get(r.id);waiting.delete(r.id);r.error?reject(Error(JSON.stringify(r.error))):resolve(r.result)}};
 const call=(method,params={})=>new Promise((resolve,reject)=>{const id=++seq;waiting.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}))});
 const evaluate=async expression=>(await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true})).result?.value;
 await call('Page.enable');await call('Runtime.enable');await call('Emulation.setDeviceMetricsOverride',{width:1440,height:1100,deviceScaleFactor:1,mobile:false});await call('Page.navigate',{url});
 let body='';let found=false;
 for(let i=0;i<180;i++){await pause(1000);body=await evaluate('document.body.textContent');if((body?.includes('Find your next')||body?.includes('Find the asset'))){found=true;break;}if(i%20===19)console.log('Waiting for app:',body?.slice(-1000),await evaluate('JSON.stringify({title:document.title,inputs:document.querySelectorAll("input").length,html:document.body.innerHTML.slice(-500)})'));}
 if(!found)throw Error('App UI not ready: '+body?.slice(0,1500));
 console.log('Live app UI loaded');
 await evaluate(`(()=>{const input=document.querySelector('[data-testid="stTextInput"] input');if(!input)throw Error('No search input');const setter=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set;setter.call(input,'wooden chair');input.dispatchEvent(new Event('input',{bubbles:true}));input.dispatchEvent(new Event('change',{bubbles:true}));input.blur();return true})()`);
 await pause(500);
 await evaluate(`(()=>{const button=[...document.querySelectorAll('button')].find(b=>(b.innerText.includes('Find assets')||b.innerText.includes('Search assets')));if(!button)throw Error('No search button');button.click();return true})()`);
 let success=false;
 for(let i=0;i<180;i++){await pause(1000);body=await evaluate('document.body.textContent');if(body?.includes('Top matches')){success=true;break;}if(body?.includes('Search unavailable:'))throw Error(body.slice(body.indexOf('Search unavailable:'),body.indexOf('Search unavailable:')+1500));if(i%20===19)console.log('Waiting for search:',body?.slice(-700));}
 if(!success)throw Error('Search timed out: '+body?.slice(-1200));
 const shot=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true});writeFileSync(url.includes('127.0.0.1')?'results/ui-preview.png':'results/live-app.png',Buffer.from(shot.data,'base64'));
 writeFileSync(url.includes('127.0.0.1')?'results/ui-verification.json':'results/live-verification.json',JSON.stringify({url,search:'wooden chair',live_text_search:true,resultButtons:await evaluate(`document.querySelectorAll('a').length`),verifiedAt:new Date().toISOString()},null,2));
 console.log('LIVE SEARCH PASSED:',body.slice(body.indexOf('Top matches'),body.indexOf('Top matches')+1000));
 await call('Browser.close').catch(()=>{});
}catch(e){console.error(String(e));process.exitCode=1;}finally{ws?.close();chrome.kill('SIGTERM');}
