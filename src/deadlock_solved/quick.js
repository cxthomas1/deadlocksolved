// The top of a hero page: everything needed during a match on one screen, and the same as a
// picture. It only shows what the sections further down explain. Put in front of route() in
// page.html, whose hero() and typed() call quick() and quickSave().
const QSTAGE=['Lane','Mid','Late'];
// What becomes of each buy: built into a later one, sold for a later one, or kept to the end.
// The buys of a long game are the end of the late game.
const qAll=s=>[...s.path,...(s.longer?s.longer.path:[])];
const qBuys=s=>qAll(s).map((p,i,all)=>{
 const k=all.findIndex((q,j)=>j>i&&(q.from.includes(p.item)||q.sell.some(x=>x.item==p.item))),q=all[k];
 return{p,n:i+1,to:k<0?null:{n:k+1,sold:!q.from.includes(p.item)}}});
const qRows=s=>{const b=qBuys(s);return stages(s).map((a,k)=>({k,end:k==2?s.typical_end:0,buys:[...a.map(p=>b[s.path.indexOf(p)]),...(k==2?b.slice(s.path.length):[])]})).filter(r=>r.buys.length)};
// The first buy that comes after most games have ended: a line in front of it says so.
const qPast=r=>r.end?r.buys.findIndex(b=>b.p.total>r.end):-1,qLine=r=>`<li class="q-end" role="separator" title="Most games end around ${n0(r.end)} souls"><b>Most games end here</b></li>`;
const qGone=t=>t.sold?`sell at ${t.n}`:`goes into ${t.n}`;
const qK=x=>`${(x/1000).toFixed(1)}k`,qUntil=r=>{const p=r.buys[r.buys.length-1].p;return`${p.time==null?'':`to ${clock(p.time)}, `}${qK(p.total)} souls${r.end&&p.total>r.end?`. Most games end around ${qK(r.end)}`:''}`};
const qMaxed=s=>s.abilities.steps.filter(x=>x.level==3).map(x=>x.ability);
const qPrice=p=>(p.from.length?'+':'')+n0(p.price);  // an upgrade costs what is left to pay
// Which ability an item is imbued on: its picture and name, on the item itself.
const qImbue=(a,all=[])=>`<span class="q-im" title="Imbue: ${(all.length?all.filter(x=>x.share>=.1||x.ability==a).map(x=>`${esc(abil(x.ability).n)} ${pc(x.share)}`):[esc(abil(a).n)]).join(', ')}">${abil(a).at?icon('spell',abil(a),abil(a).n):''}${esc(abil(a).n)}</span>`;
const qTile=s=>({p,n,to})=>`<li class="${item(p.item).s}${to?' gone':''}"><i>${n}</i>${pic(p.item)}<b>${esc(item(p.item).n)}</b><span>${qPrice(p)}${to&&!to.sold?`, into ${to.n}`:''}</span>${p.imbue?qImbue(p.imbue,s.imbues[p.item]):''}${to&&to.sold?`<span class="out">${qGone(to)}</span>`:''}${qSkip(s,p)?'<span class="out">fine to skip</span>':''}</li>`;
// Which buy an optional item takes the place of, and what that costs. Without `instead`: nothing.
// An emergency buy on top of the build: it replaces nothing and is of no use later (the owner's rule).
const HEAL='Lost the first wave badly? Buy one now, then carry on with the build.',EARLY='Only to heal in lane, on top of the build';
const qRated=(s,i)=>{const r=s.situational.find(r=>r.item==i);return r&&r.effect?r.effect.verdict:''};
// Also what is a weak buy for this build otherwise: it is for the moment you need it.
const qHealOpts=s=>s.healing?s.healing.options:[];
// A long-game buy that is worse than others at its price. The same rule as in the notes of the page.
const qSkip=(s,p)=>!s.path.includes(p)&&(qRated(s,p.item)?qRated(s,p.item)=='clearly worse':p.worse);
const qHeals=(s,i)=>qHealOpts(s).some(r=>r.item==i),qSouls=x=>(x>0?'+':'−')+n0(Math.abs(x));
const qCost=(s,i)=>{const r=(s.instead||{})[i];return!r||qHeals(s,i)?'':[r.costs?`${qSouls(r.costs)} now`:'',r.then==null?'':`${qSouls(r.more)} at buy ${r.then+1}`].filter(Boolean).join(', ')};
// In words, for the tables.
const qFor=(s,i)=>{if(qHeals(s,i))return EARLY;const n=qAll(s).findIndex(p=>p.item==i);if(n>=0)return`Buy ${n+1}, in a long game`;const r=(s.instead||{})[i],c=qCost(s,i);return r?`<b>Replaces buy ${r.buy+1}, ${esc(item(s.path[r.buy].item).n)}</b>${c?` (${c})`:''}`:s.instead?'Extra buy':''};
// In pictures: the item, an arrow, and the buy it replaces with its number.
const qOpt=(s,i,text)=>{const r=qHeals(s,i)?null:(s.instead||{})[i],o=r&&s.path[r.buy].item,c=qCost(s,i);
 return`<li>${pic(i)}${r?`<i>→</i><span class="q-old">${pic(o)}<u>${r.buy+1}</u></span>`:''}<p><b>${esc(item(i).n)}</b>${r?`<span>for <b>${esc(item(o).n)}</b></span>`:s.instead&&!qHeals(s,i)?'<span>extra buy</span>':''}${text||c?`<span>${[text,c].filter(Boolean).join(' · ')}</span>`:''}${s.imbues[i]?qImbue(s.imbues[i][0].ability,s.imbues[i]):''}</p></li>`};
function qHealing(h,s){
 const x=s.healing,o=qHealOpts(s);if(!x||!x.own.length&&!o.length)return'';
 return`<section><h3>Lane healing</h3>${o.length?`<p>${HEAL}</p>`:''}<ul>${x.own.map(n=>`<li>${pic(s.path[n].item)}<p><b>${esc(item(s.path[n].item).n)}</b><span>in this build, buy ${n+1}</span></p></li>`).join('')}${o.map(r=>qOpt(s,r.item,'')).join('')}</ul></section>`}
// What long games would add far later than players really buy it.
function qEarly(s,used){
 const a=(s.longer&&s.longer.early||[]).filter(x=>!used.has(x.item));a.forEach(x=>used.add(x.item));
 return a.length?`<section><h3>Early or not at all</h3><ul>${a.map(x=>qOpt(s,x.item,`by ${qK(x.usual)} souls`)).join('')}</ul></section>`:''}
const qFine=e=>e&&!['clearly worse','leans worse','not enough data'].includes(e.verdict);
// Good is only what wins more. The rest is often bought and too close to call.
const qGood=r=>['clearly helps','leans good'].includes(r.effect.verdict);
function qSwaps(s,used){
 const a=s.situational.filter(r=>qFine(r.effect)&&!used.has(r.item)&&(!s.instead||s.instead[r.item])).sort((a,b)=>qGood(b)-qGood(a)).slice(0,3);a.forEach(r=>used.add(r.item));
 const part=(t,l)=>l.length?`<section><h3>${t}</h3><ul>${l.map(r=>qOpt(s,r.item,r.time==null?'':`around ${clock(r.time)}`)).join('')}</ul></section>`:'';
 return part('Good swaps',a.filter(qGood))+part('Common swaps, about as good',a.filter(r=>!qGood(r)))}
const qFace=id=>{const h=H.find(h=>h.id==id),n=esc(D.names[id]);return h?`<span class="q-foe" role="img" aria-label="${n}" title="${n}">${face(h)}</span>`:n};
function qFoes(s,used){
 const a=s.counters.filter(r=>!r.in_path&&qFine(r.effect)&&!/worse/.test(qRated(s,r.item))&&!used.has(r.item)).slice(0,3);
 return a.length?`<section><h3>Against certain heroes</h3><ul>${a.map(r=>qOpt(s,r.item,'').replace('</p></li>',`<span class="q-foes">vs ${r.heroes.slice(0,3).map(t=>qFace(t.hero)).join('')}</span></p></li>`)).join('')}</ul></section>`:''}
function quick(h,s,name,sure=''){return safely(()=>{
 if(!s.path)return'';
 const used=new Set([...qAll(s).map(p=>p.item),...qHealOpts(s).map(r=>r.item)]),opt=qHealing(h,s)+qEarly(s,used)+qSwaps(s,used)+qFoes(s,used);
 return`<section class="quick" aria-label="The build at a glance"><div class="q-top"><h2>${esc(name)} build</h2>${sure}<span class="dim small q-dash">Dashed: not kept</span><nav class="q-jump" aria-label="In this build"><button type="button" data-to="q-ab">Abilities ↓</button>${opt?'<button type="button" data-to="q-opt">Optional ↓</button>':''}</nav><button id="qsave" type="button">Save JPG</button></div>
 <div class="q-main"${opt?'':' style="grid-template-columns:minmax(0,1fr)"'}><div><div class="q-rows">${qRows(s).map(r=>`<div class="q-row"><p><b>${QSTAGE[r.k]}</b> ${qUntil(r)}</p><ol class="q-items">${r.buys.map((b,i)=>(i==qPast(r)?qLine(r):'')+qTile(s)(b)).join('')}</ol></div>`).join('')}</div>
 <div class="q-ab" id="q-ab"><p>Finish ${qMaxed(s).map(a=>`<b>${esc(abil(a).n)}</b>`).join(', then ')}. <span class="dim small"><b class="un">●</b> unlock <b class="on">1</b> <b class="on">2</b> <b class="on">5</b> upgrade, and its ability points</span></p>${abGrid(h,s)}</div></div>${opt?`<div class="q-opt" id="q-opt">${s.instead?'<p class="q-key">Optional → what it replaces</p>':''}${opt}</div>`:''}</div></section>`})}

// ---- the picture: the build order and the ability order, nothing else ----
// The icon sheets are inside the page's styles. Each is read once.
const qSheets={};
const qSheet=k=>qSheets[k]??=new Promise(done=>{
 const e=document.createElement('span');e.className='i-'+k;e.hidden=true;document.body.append(e);
 const url=(getComputedStyle(e).backgroundImage.match(/^url\("?(.*?)"?\)$/)||[])[1];e.remove();
 if(!url)return done(null);
 const img=new Image();img.onload=()=>done(img);img.onerror=()=>done(null);img.src=url});
async function quickPicture(h,s,name){
 // The colours of the page, so that both always match.
 const css=getComputedStyle(document.documentElement),K=Object.fromEntries(['bg','panel','line','ink','dim','gold','bad','weapon','vitality','spirit'].map(k=>[k,css.getPropertyValue('--'+k).trim()]));
 const FONT='"Alegreya Sans","Segoe UI",sans-serif',f=(px,w=700)=>`${w} ${px}px ${FONT}`;
 await Promise.all([400,700,800].map(w=>document.fonts.load(`${w} 20px "Alegreya Sans"`).catch(()=>0)));
 const [items,spells,faces]=await Promise.all(['item','spell','face'].map(qSheet));
 const W=1080,M=30,COLS=7,GAP=10,TW=(W-2*M-GAP*(COLS-1))/COLS,TH=188,NAME=250,CELL=(W-2*M-NAME)/16,AH=46,rows=qRows(s),steps=s.abilities.steps;
 const lines=r=>Math.ceil(r.buys.length/COLS),H=M+96+rows.reduce((a,r)=>a+44+lines(r)*(TH+GAP),0)+44+38+26+h.abilities.length*(AH+4)+48;
 const c=document.createElement('canvas');c.width=W;c.height=H;const g=c.getContext('2d',{alpha:false});
 const box=(x,y,w,h,r,fill)=>{g.fillStyle=fill;g.beginPath();g.roundRect(x,y,w,h,r);g.fill()};
 const say=(t,x,y,font,fill=K.ink,align='left')=>{g.font=font;g.fillStyle=fill;g.textAlign=align;g.fillText(t,x,y)};
 // Text that is cut into at most `max` lines and made smaller until it fits.
 const wrap=(t,w,px,max)=>{for(;;px--){g.font=f(px);const out=[''];for(const word of t.split(' ')){const l=out[out.length-1],n=l?l+' '+word:word;if(g.measureText(n).width<=w||!l)out[out.length-1]=n;else out.push(word)}if(px<=11||out.length<=max&&out.every(l=>g.measureText(l).width<=w))return{px,out:out.slice(0,max)}}};
 const art=(img,x,at,left,top,size)=>{
  if(!img||!at)return say(x[0],left+size/2,top+size*.7,f(size*.6),K.ink,'center');
  const cell=img.width/16,n=Math.round(img.height/cell),[a,b]=at.split(' ').map(parseFloat);
  g.drawImage(img,Math.round(a/100*15)*cell,Math.round(b/100*(n-1))*cell,cell,cell,left,top,size,size)};
 g.fillStyle=K.bg;g.fillRect(0,0,W,H);
 let y=M;g.save();g.beginPath();g.roundRect(M,y,80,80,10);g.clip();g.fillStyle=h.color;g.fillRect(M,y,80,80);art(faces,h.name,h.at,M,y,80);g.restore();
 say(h.name,M+98,y+38,f(42,800));say(`${name} build`,M+98,y+70,f(26,400),K.dim);y+=96;
 for(const r of rows){
  say(QSTAGE[r.k],M,y+30,f(26,800),K.gold);const x0=M+g.measureText(QSTAGE[r.k]).width+14;say(qUntil(r)+(qPast(r)<0?'':' (gold line)'),x0,y+30,f(20,400),K.dim);y+=44;
  r.buys.forEach(({p,n,to},i)=>{
   const x=M+i%COLS*(TW+GAP),top=y+Math.floor(i/COLS)*(TH+GAP),mid=x+TW/2,it=item(p.item);
   if(i==qPast(r))box(x-GAP/2-2,top,4,TH,2,K.gold);
   box(x,top,TW,TH,8,to?K.bg:K.panel);if(to){g.strokeStyle=K.dim;g.setLineDash([6,5]);g.lineWidth=2;g.beginPath();g.roundRect(x+1,top+1,TW-2,TH-2,8);g.stroke();g.setLineDash([])}
   box(x,top,TW,6,[8,8,0,0],K[it.s]);art(items,it.n,it.at,mid-32,top+14,64);say(n,x+9,top+31,f(22,800));
   const t=wrap(it.n,TW-10,19,2);let ty=top+98;t.out.forEach(l=>{say(l,mid,ty,f(t.px),K.ink,'center');ty+=20});
   say(qPrice(p),mid,top+140,f(17,400),K.dim,'center');
   let ny=top+159;for(const [note,col,at] of [p.imbue&&[abil(p.imbue).n,K.spirit,abil(p.imbue).at],to&&[qGone(to),to.sold?K.bad:K.dim],qSkip(s,p)&&['fine to skip',K.bad]].filter(Boolean)){const q=wrap(note,TW-8-(at?22:0),16,1),half=(at?22:0)/2;say(q.out[0],mid+half,ny,f(q.px),col,'center');if(at)art(spells,note,at,mid-half-g.measureText(q.out[0]).width/2-2,ny-16,20);ny+=19}});
  y+=lines(r)*(TH+GAP)}
 say('Abilities',M,y+30,f(26,800),K.gold);y+=44;
 const last=wrap(`Finish ${qMaxed(s).map(a=>abil(a).n).join(', then ')}.`,W-2*M,20,1);say(last.out[0],M,y+22,f(last.px));y+=38;
 for(let i=0;i<16;i++)say(i+1,M+NAME+i*CELL+(CELL-4)/2,y+18,f(17,400),K.dim,'center');y+=26;
 h.abilities.forEach(id=>{
  const a=abil(id),q=wrap(a.n,NAME-56,20,1);art(spells,a.n,a.at,M,y+4,38);say(q.out[0],M+48,y+30,f(q.px));
  for(let i=0;i<16;i++){const x=steps[i],on=x&&x.ability==id,left=M+NAME+i*CELL;
   box(left,y,CELL-4,AH,6,!on?K.panel:x.level?K.spirit:K.ink);if(on)say(x.level?x.cost:'●',left+(CELL-4)/2,y+31,f(22,800),x.level?'#1d0f33':K.bg,'center')}
  y+=AH+4});
 say('● unlocks the ability. Numbers are the ability points an upgrade costs.',M,y+22,f(17,400),K.dim);y+=22;
 say(`Dashed: does not stay in the final build. Deadlock Solved, ${F.run?F.run.patch.title+'. ':''}Data: deadlock-api.com, ${span}.`,M,y+24,f(17,400),K.dim);
 return c}
function quickSave(h,s,name){
 document.querySelectorAll('.q-jump button').forEach(b=>b.onclick=()=>$(b.dataset.to).scrollIntoView());
 const b=$('qsave');if(!b)return;
 b.onclick=async()=>{
  let word='Saved';b.disabled=true;
  try{
   const c=await quickPicture(h,s,name),blob=await new Promise(r=>c.toBlob(r,'image/jpeg',.92));
   if(!blob)throw Error('no picture');
   const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=`${slug(h.name)}-${slug(name)}-build.jpg`;
   document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),60000);
  }catch(e){console.error(e);word='Could not save'}
  b.disabled=false;b.textContent=word;setTimeout(()=>{b.textContent='Save JPG'},2000)}}
