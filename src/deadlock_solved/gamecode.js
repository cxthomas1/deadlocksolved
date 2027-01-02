// "Copy build": the build as the text that the game's own "Paste Build" reads. That text is a zstd
// frame of a protobuf message, as base64. The frame holds the message as it is, without compression,
// which every zstd reader accepts. gcCode() needs nothing of the page, so that it can be tested alone.
const gcNum=n=>{let v=BigInt.asUintN(64,BigInt(n));const o=[];do{const b=Number(v&127n);v>>=7n;o.push(v?b|128:b)}while(v);return o};
const gcInt=(k,n)=>[...gcNum(k<<3),...gcNum(n)];
const gcSub=(k,b)=>[...gcNum(k<<3|2),...gcNum(b.length),...b];
const gcText=(k,t)=>t?gcSub(k,new TextEncoder().encode(t)):[];
const gcFloat=(k,x)=>[...gcNum(k<<3|5),...new Uint8Array(new Float32Array([x]).buffer)];
// Sizes of the boxes in the shop, as in builds published in the game: 545 for 6 items a row, 170
// high for one row of items and 315 for two.
const gcWide=c=>88*c+17,gcHigh=r=>145*r+25;
// One line of boxes from the parts that have items: they share one height, and fill the width.
function gcLine(boxes){
 const on=boxes.filter(b=>b.items.length);if(!on.length)return[];
 const cols=on.length==1?[11]:on.length==2?[6,5]:[6,on[1].items.length,5-on[1].items.length];
 const rows=Math.max(...on.map((b,i)=>Math.ceil(b.items.length/cols[i])));
 return on.map((b,i)=>({...b,width:gcWide(cols[i]),height:gcHigh(rows)}))}
// b: {hero, name, about, time, boxes:[{name, optional, width, height, items:[{id, note, imbue}]}],
// steps:[{ability, level, cost}]}. Level 0 is the unlock, which is paid from a purse of its own.
function gcCode(b){
 const boxes=b.boxes.map(x=>gcSub(1,[...x.items.flatMap(i=>gcSub(1,[...gcInt(1,i.id),...gcText(2,i.note),...(i.imbue?gcInt(5,i.imbue):[])])),...gcText(2,x.name),...gcFloat(4,x.width),...gcFloat(5,x.height),...(x.optional?gcInt(6,1):[])]));
 const steps=b.steps.map(s=>gcSub(1,[...gcInt(1,s.ability),...gcInt(2,s.level?1:2),...gcInt(3,s.level?-s.cost:-1)]));
 const m=[...gcInt(1,1),...gcInt(2,b.hero),...gcInt(4,b.time),...gcText(5,b.name),...gcText(6,b.about),...gcSub(10,[...boxes.flat(),...gcSub(2,steps.flat())])];
 const n=m.length,size=n-256,block=n<<3|1;
 if(n<256||n>65000)throw Error('build of an odd size');
 return btoa(String.fromCharCode(0x28,0xb5,0x2f,0xfd,0x60,size&255,size>>8,block&255,block>>8&255,block>>16)+m.map(x=>String.fromCharCode(x)).join(''))}

// What the page shows at the top of a hero page, in boxes: on the left the order, on the right what
// is optional in that part of the game. What only long games buy has a box of its own.
function gcBuild(h,s,name){
 const all=qBuys(s),buy=n=>item(all[n].p.item).n,late=p=>p.total>s.typical_end;
 const own=({p,to})=>({id:p.item,imbue:p.imbue,note:[to&&to.sold?`Sell for ${buy(to.n-1)}`:'',qSkip(s,p)?'Fine to skip':''].filter(Boolean).join('. ')});
 const extra=({i,heroes,text})=>{const r=qIn(s,i),w=qWhy(i),im=s.imbues[i];
  const after=r&&r.after!=null?r.after?`after ${buy(r.after-1)}`:'first':'',old=r&&r.buy!=null?buy(r.buy):'';
  const note=[w||(heroes.length?`vs ${heroes.map(t=>D.names[t]).join(', ')}`:''),text||after,old?`${after?'then skip':'instead of'} ${old}`:''].filter(Boolean).join(', ');
  return{id:i,imbue:im&&im[0].ability,note:note&&note[0].toUpperCase()+note.slice(1)}};
 const rows=qRows(s),picks=qPicks(s),order=k=>(rows.find(r=>r.k==k)||{buys:[]}).buys;
 const boxes=[0,1,2].flatMap(k=>gcLine([
  {name:QSTAGE[k],items:order(k).filter(b=>k<2||!late(b.p)).map(own)},
  {name:'Healing',optional:1,items:k?[]:qHealOpts(s).map(r=>({id:r.item}))},
  {name:QSTAGE[k],optional:1,items:picks[k].map(extra)}]));
 boxes.push(...gcLine([{name:'Late, if the game goes long',items:order(2).filter(b=>late(b.p)).map(own)}]));
 const sign=' | Deadlock Solved';
 return{hero:h.id,name:name.slice(0,50-sign.length)+sign,time:Math.floor(Date.now()/1000),steps:s.abilities.steps,boxes,
  about:`${h.name}, from ranked matches of ${span}. Optional items: one at a time. https://deadlocksolved.pages.dev/${location.hash}`}}
async function gcCopy(t){
 try{await navigator.clipboard.writeText(t)}
 catch{  // not allowed, for example inside another page: the old way
  const e=document.createElement('textarea');e.value=t;e.style.cssText='position:fixed;opacity:0';document.body.append(e);e.select();
  const ok=document.execCommand('copy');e.remove();if(!ok)throw Error('not copied')}}
function gcButton(h,s,name){
 const b=$('qcopy'),say=$('qcopied');if(!b)return;
 b.onclick=async()=>{
  try{await gcCopy(gcCode(gcBuild(h,s,name)));b.textContent='Copied';
   say.innerHTML=`In the game, as ${esc(h.name)}: <b>Shop → Build Browser → Create new Build → Paste Build → Save Changes</b>`}
  catch(e){console.error(e);b.textContent='Could not copy'}
  setTimeout(()=>{b.textContent='Copy build'},2000)}}
