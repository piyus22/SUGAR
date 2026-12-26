const F=document.getElementById('f'),wait=ms=>new Promise(r=>setTimeout(r,ms)),post=b=>fetch('/result',{method:'POST',body:JSON.stringify(b)});
const Q=new URLSearchParams(location.search),tag=(Q.get('name')||'run').replace(/\W/g,'');
const log=[];const say=(k,v)=>{log.push(k+': '+(Array.isArray(v)?(v.join('; ')||'ok'):v));document.getElementById('s').textContent=k;if(!k.startsWith('  '))post({name:tag,log})};
const load=(h,w,ht)=>new Promise(r=>{F.style.width=w+'px';F.style.height=ht+'px';F.onload=()=>r();F.src='/?'+Math.random()+h});
const W=()=>F.contentWindow,D=()=>F.contentDocument,q=s=>D().querySelector(s);
const hook=()=>{W().addEventListener('error',e=>say('PAGE ERROR',e.message));W().addEventListener('unhandledrejection',e=>say('REJECTED',String(e.reason)));for(const k of ['error','warn']){const o=W().console[k];W().console[k]=(...a)=>{say('CONSOLE',a.join(' ').slice(0,200));o(...a)}}D().addEventListener('securitypolicyviolation',e=>say('CSP',e.violatedDirective+' '+e.blockedURI))};
function geo(){const w=W(),d=D(),o=[];if(d.documentElement.scrollWidth>w.innerWidth)o.push('sideways '+(d.documentElement.scrollWidth-w.innerWidth));
const vis=e=>{if(e.closest('.visually-hidden,textarea,select,.live,.skip')||(e.tagName!='SUMMARY'&&e.closest('details:not([open])')))return false;const q=e.getBoundingClientRect();if(!q.width)return false;for(let n=e;n&&n.nodeType==1;n=n.parentElement){const c=w.getComputedStyle(n);if(c.visibility=='hidden'||c.display=='none'||c.opacity<.1)return false}return true};
const r=[...d.querySelectorAll('main *,.nav a')].filter(e=>[...e.childNodes].some(n=>n.nodeType==3&&n.data.trim())&&vis(e)).map(e=>{const g=d.createRange();g.selectNodeContents(e);const q=g.getBoundingClientRect(),f=parseFloat(w.getComputedStyle(e).fontSize)*.12;return[e,e.textContent.trim().slice(0,20),q.left,q.top+f,q.right,q.bottom-f]});
r.forEach((a,i)=>{if(a[2]<-1||a[4]>w.innerWidth+1)o.push(`"${a[1]}" off screen`);r.slice(i+1).forEach(c=>{if(!a[0].contains(c[0])&&!a[0].closest('.tip')&&!c[0].closest('.tip')&&Math.min(a[4],c[4])-Math.max(a[2],c[2])>2&&Math.min(a[5],c[5])-Math.max(a[3],c[3])>5)o.push(`"${a[1]}" over "${c[1]}"`)})});
d.querySelectorAll('main a,main button,main select,main summary,main .tabs label,main .seg label,.nav a').forEach(e=>{if(vis(e)&&e.getBoundingClientRect().height<32)o.push('small '+e.textContent.trim().slice(0,12))});
if(/NaN|undefined|Infinity/.test(d.querySelector('main').innerText))o.push('NaN shown');return o}
const set=(s,v)=>{const e=q(s);e.value=v;e.dispatchEvent(new (W().Event)('input',{bubbles:true}))};
const km=()=>['#km-score','#km-error'].map(s=>q(s).textContent).join(' # ')+(q('#kmplot .tool__result').hidden?' hidden':' shown');
const grab=name=>new Promise(r=>{const w=W(),c=q('#cells');const f=()=>{w.gsap.ticker.remove(f);const k=document.createElement('canvas');k.width=c.width;k.height=c.height;const x=k.getContext('2d');x.fillStyle='#f6f7f8';x.fillRect(0,0,k.width,k.height);x.drawImage(c,0,0);const p=x.getImageData(0,0,k.width,k.height).data;let red=0;for(let i=0;i<p.length;i+=4)if(p[i]-p[i+1]>14)red++;post({name,png:k.toDataURL('image/png')});r((100*red/(p.length/4)).toFixed(1)+'% red, '+k.width+'x'+k.height)};w.gsap.ticker.add(f);setTimeout(()=>r('NO FRAME DRAWN'),4000)});
const fps=(ms,step)=>new Promise(r=>{let n=0,t0=performance.now(),last=t0,worst=0;const f=t=>{n++;worst=Math.max(worst,t-last);last=t;if(step)step((t-t0)/ms);t-t0<ms?W().requestAnimationFrame(f):r(`${(1000*n/(t-t0)).toFixed(0)} fps, longest gap ${worst.toFixed(0)} ms`)};W().requestAnimationFrame(f)});
(async()=>{say('browser',navigator.userAgent+' window '+innerWidth+'x'+innerHeight+' dpr '+devicePixelRatio);
const sizes=Q.get('size')?[Q.get('size')=='full'?[innerWidth,innerHeight]:Q.get('size').split('x').map(Number)]:[[1280,720],[390,664]];
for(const [w,h] of sizes){const n=w+'x'+h;try{
await load('#tool',w,h);hook();await wait(1500);say(n+' fonts',D().fonts?[...D().fonts].map(f=>f.family.replace(/"/g,'')+' '+f.status).join():'?');
say(n+' survival',geo());say(' answer',q('#cox-answer').textContent);q('#estimate summary').click();await wait(150);say(' More',geo());
set('#cox-form [name=age]',80);say(' age 80',q('#cox-answer').textContent);
q('label[for=tab-screen]').click();await wait(200);say(n+' risk',geo());say(' answer',q('#screen-risk').textContent);q('#screen summary').click();set('#screen-form [name=male]','0');await wait(150);say(' More',geo());
q('label[for=tab-kmplot]').click();await wait(200);q('#kmplot .km__form summary').click();q('#kmplot .tool__result summary').click();await wait(150);say(n+' km',geo());say(' answer',km());
q('label[for=km-m3]').click();await wait(200);say(' nhanes',geo());say(' answer',km());
q('label[for=km-m2]').click();await wait(150);say(' own',geo());say(' answer',km());for(const v of ['1,1\nInfinity,0\n3,1','1,1\n2,yes','1,1,A\n\n2,0,A\n3,1,B\n4,0,B']){set('#km-data',v);say(' data',km());say(' geo',geo())}
let s='';for(let i=0;i<20000;i++)s+=`${(i*7919%100003)/100},${i%3?1:0},${i%2?'A':'B'}\n`;let t=performance.now();set('#km-data',s);say(' 20,000 rows',(performance.now()-t).toFixed(0)+' ms');set('#km-data','1,1\n2,0');
const svg=q('#km-chart svg'),b=svg.getBoundingClientRect();svg.dispatchEvent(new (W().PointerEvent)('pointerdown',{clientX:b.left+b.width/2,clientY:b.top+60,pointerType:'touch',bubbles:true}));svg.dispatchEvent(new (W().PointerEvent)('pointerleave',{pointerType:'touch'}));say(' tap readout',q('#km-chart .tip').hidden?'NO':q('#km-chart .tip').textContent);
W().location.hash='#about';await wait(400);say(n+' about',geo());
await load('',w,h);hook();await wait(4000);say(n+' home',(D().documentElement.classList.contains('is-still')?'NOT DRAWN ':'')+(geo().join('; ')||'ok'));say(' picture',await grab(tag+n+'top'));say(' at rest',await fps(3000));
const H=q('#story').offsetHeight-W().innerHeight;say(' scrolling',await fps(6000,f=>W().scrollTo(0,H*Math.min(1,f))));await wait(1200);
for(const f of [.16,.24,.44,.72,1]){W().scrollTo(0,H*f);await wait(1500);say(' scroll '+f,geo());if(f!=.72)say('  picture',await grab(tag+n+'at'+f*100))}
}catch(e){say(n+' FAILED',e.message+' '+(e.stack||'').slice(0,300))}}
await post({name:tag,log});document.getElementById('s').textContent='finished';document.title='finished'})();
