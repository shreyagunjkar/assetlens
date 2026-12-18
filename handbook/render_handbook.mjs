import {spawn} from 'node:child_process';
import {resolve} from 'node:path';
const source=resolve('handbook/AssetLens_Project_Handbook.html');
const target=resolve('handbook/AssetLens_Project_Handbook.pdf');
const chrome=spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',['--headless','--disable-gpu','--no-first-run','--no-default-browser-check','--no-pdf-header-footer','--user-data-dir=/private/tmp/assetlens-handbook-chrome','--print-to-pdf='+target,'file://'+source],{stdio:['ignore','ignore','pipe']});
let error='';chrome.stderr.on('data',b=>{error+=b.toString()});
const timer=setTimeout(()=>chrome.kill('SIGTERM'),60000);
chrome.on('exit',code=>{clearTimeout(timer);if(code!==0){console.error(error.slice(-1500));process.exitCode=1;}else console.log('Printed handbook',target)});
