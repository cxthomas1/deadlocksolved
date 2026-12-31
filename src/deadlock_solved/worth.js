// Worth trying: changes to our builds that hardly anyone plays. The numbers come ready from the
// Simulation, a tool of its own (simulation/ideas.py). Put in front of route() in page.html, which
// calls worth() and worthLink(). Without its file, this part is not in the page.
const W=D.worth,wtBy=Object.fromEntries(H.filter(h=>W.heroes[h.id]).map(h=>[h.id,h])),wtN=Object.keys(wtBy).length;
const wtList=(a,w)=>a.length>1?`${a.slice(0,-1).join(', ')} ${w} ${a[a.length-1]}`:a[0],wtNum=n=>['no','one','two','three','four','five','six','seven','eight','nine','ten'][n]||String(n);
const wtBuild=(h,i)=>h.styles.length>1?`the ${esc(h.styles[i].name)} build`:'the Solved build',wtTag='<span class="tag warn">Not proven</span>';
const wtPm=(m,e)=>`${sg(m)} ± ${e.toFixed(1)}`,wtCap=s=>s[0].toUpperCase()+s.slice(1),wtTimes=n=>`${n0(Math.round(n/1000))},000`;
// Both tests of a hero in one number: their mean, and the larger error.
const wtGain=x=>[x.tests.reduce((a,t)=>a+t[0],0)/x.tests.length,Math.max(...x.tests.map(t=>t[1]))];
// Items that only pay off against some enemy teams. `else_`: what to buy against the others.
function wtFoes(i,else_){
 const a=W.answers[i];if(!a)return'';
 if(!a.foes.length)return'It adds nothing against about a third of enemy teams, and we cannot say which heroes make the difference.';
 return`Best against teams with ${wtList(a.foes.map(h=>esc(D.names[h])),'or')}.${else_&&a.skip?` Otherwise keep ${esc(item(else_).n)}.`:''}`}
function wtWhen(x){
 const min=[10,15,20,25,30],ok=([m,s],k)=>m>1.96*s&&x.share[k]>=.01,k=x.times.findIndex(ok);
 if(k<0)return'';
 const [a,sa]=x.times[k],[b,sb]=x.times[4],d=(b-a)/(1.96*Math.hypot(sa,sb)),how=d>1?', and more so the longer the game goes':d<-1?', and best early':'';
 const last=x.times.findLastIndex(ok),to=last<4?`, until about ${min[last]}:00`:'';
 return k?`Good from about ${min[k]}:00 on${to||how}.`:to?`Good${to}.`:`Good at every minute we looked at, from 10:00 on${how}.`}
function wtItem(x){
 const [m,s]=x.worth[0],foes=W.answers[x.item];
 return`<li>${pic(x.item)}<b>${it(x.item)}</b><span class="n1">${wtPm(m,1.96*s)} points</span><p>${wtWhen(x)} ${wtFoes(x.item)}${foes&&foes.foes.length&&foes.skip?' Against teams with none of them it adds nothing we can measure.':''} <span class="dim">${pc(x.share[3])} of players hold it at 25:00, and it is in ${x.solved} of our ${W.tested} Solved builds.</span></p></li>`}
function wtChange(h,x,c){
 const end=h.styles[x.style].typical_end,at=`at ${n0(c.at)} souls`,n=esc(item(c.item).n),im=h.styles[x.style].imbues[c.item],target=im&&c.for?` Imbue <b>${esc(abil(im[0].ability).n)}</b>.`:'',foes=wtFoes(c.item,c.for);
 const what=c.for?`<b>${n}</b> ${at}, instead of ${esc(item(c.for).n)}.${c.into?` ${esc(item(c.into).n)} is then bought in one go.`:''}`
  :c.at>end?`<b>${n}</b> only if the game runs long (${at}). In our build it comes at ${n0(c.was)}.`:`<b>${n}</b> ${c.at<c.was?'earlier':'later'}: ${at}, not at ${n0(c.was)}.`;
 return`<li class="ch ${item(c.item).s}">${pic(c.item)}<p>${what}${target}${foes?` ${foes}`:''}${c.sure?' <span class="dim small" style="white-space:nowrap">★ steady</span>':''}</p></li>`}
function wtTile(h,x,p){
 const s=h.styles[x.style],c=x.changes.find(c=>c.item==p.item),im=s.imbues[p.item],old=s.path.find(q=>q.item==p.item),t=old&&old.imbue||c&&c.for&&im&&im[0].ability;
 return`<li class="tile ${item(p.item).s}${c?' new':''}"><div class="n">${pic(p.item)}<span>${esc(item(p.item).n)}</span></div>${c?`<p class="mark">${c.for?'new':c.at<c.was?'earlier':'later'}</p>`:''}<p><b>${n0(p.price)}</b> souls, ${n0(p.total)} in all${p.time==null?'':`, by ${clock(p.time)}`}</p>${p.from.length?`<p>built from ${names(p.from)}</p>`:''}${t?`<p>imbue <b>${esc(abil(t).n)}</b></p>`:''}${p.sell.length?`<p class="sell">Slots full? Sell ${names(p.sell)}</p>`:'<p></p>'}</li>`}
function wtHero(h){
 const x=W.heroes[h.id],[m,e]=wtGain(x),end=h.styles[x.style].typical_end,cut=x.path.findIndex(p=>p.total>end),main=cut<0?x.path:x.path.slice(0,cut),late=cut<0?[]:x.path.slice(cut),to=link(h,x.style);
 const part=(a,t)=>a.length?`<div class="stage"><h3>${t}</h3><ol class="path">${a.map(p=>wtTile(h,x,p)).join('')}</ol></div>`:'';
 const out=x.without.map(w=>w.into?`Skip ${esc(item(w.item).n)} and buy ${esc(item(w.into).n)} in one go.`:`${esc(item(w.item).n)} is left out.`).join(' ');
 return`<article class="wt" id="wt-${slug(h.name)}"><div class="wt-head">${face(h)}<div><h3>${esc(h.name)} ${wtTag}</h3><p class="dim small">Changes to <a href="${to}">${wtBuild(h,x.style)}</a>. Our tests: ${wtPm(m,e)} points, from the ${n0(x.games)} ${esc(h.name)} games that lasted over ten minutes.</p></div></div>
 <ul>${x.changes.map(c=>wtChange(h,x,c)).join('')}</ul>${out?`<p class="small">${out}</p>`:''}
 <details><summary>The whole order</summary>${part(main,'Until a typical game ends')}${part(late,'If the game runs long <span class="dim small">not tested this late</span>')}<p class="dim small" style="margin-top:12px">Abilities and everything else stay as on the <a href="${to}">hero’s page</a>.</p></details></article>`}
function wtPage(){
 const list=Object.values(wtBy).sort((a,b)=>wtGain(W.heroes[b.id])[0]-wtGain(W.heroes[a.id])[0]),pts=a=>wtList(a.map(v=>sg(v)),'and'),N=W.near.all,T=W.near.these,these=wtN==1?'this one':`these ${wtNum(wtN)}`;
 const whole=Math.max(...list.map(h=>W.heroes[h.id].whole)),few=whole<.005?'fewer than 1 in 200 players':whole<.015?'about 1 in 100 players or fewer':`at most ${pc(whole)} of players`,off=[...new Set(W.cost.map(c=>Math.abs(c[0]).toFixed(1)))],gap=x=>`${x.gap[0]<0?'−':''}${Math.abs(x.gap[0]).toFixed(1)} ± ${(1.96*x.gap[1]).toFixed(1)}`;
 return`<section class="band deep alley"><h1>Worth trying</h1><p style="margin:14px 0 0">${wtTag}</p><p style="margin:10px 0 0">Changes to our builds that hardly anyone makes all together: at 25:00, ${few} hold all the new items. The numbers come from real ranked games, but nobody has tested these builds on purpose. If they work, the difference is small: half a win to one win more in 100 games with all changes of a hero, and less with one or two.</p><p style="margin:10px 0 0"><b>How to use it:</b> play our build, take one or two of the ★ changes and see if they suit you. The best-supported builds are on the <a href="#heroes">hero pages</a>.</p></section>
 <section class="band"><h2>${wtCap(wtNum(W.items.length))} items strong players may buy too rarely</h2><p>What each one adds while you hold it, in points of win rate, against other items for the same souls. Counted over all heroes and everyone in the ${n0(F.matches)} ranked matches, with the state of the match held fixed. ± is the 95% range.</p><p class="dim small">The hero pages ask something else: whether buying an item right then beats other buys. So the two can disagree.</p>
 <ul class="wt-items">${W.items.map(wtItem).join('')}</ul></section>
 <section class="band deep"><h2>${wtCap(wtNum(wtN))} ${wtN==1?'hero':'heroes'} to try them on</h2><p>We changed up to four things in the Solved build of all ${W.tested} heroes. On ${these}, builds made this way came out clearly better in both of our tests. They are here because they passed both, so their own numbers are probably too good. Expect half a point to one point, as said above.</p><p class="dim small">★ steady: all four builds we made from half of the players brought this item in and gave the other one up, or moved it the same way. For the rest, two or three of the four did.</p>${list.map(wtHero).join('')}</section>
 <section class="band"><h2>How far to trust this</h2><div class="two"><div><h3>Where it comes from</h3><p>For every player we looked at how much more often they won than the state of their match said, and which of their items explain that. The changed builds follow from those item numbers. They come from the same ${n0(F.matches)} ranked matches as the builds.</p>
 <h3>How it was tested</h3><p>We made each changed build from one half of the players and valued it with the other half. Then we split the players another way and did it all again. Over all ${W.tested} heroes the changed builds came out at ${pts(W.average)} points. They were clearly better on ${W.clear[0]} heroes in the first test and on ${W.clear[1]} in the second, so which heroes gain most may well be luck.</p><p>The orders shown here are made from all players, using only items in, items out and moves that at least two of those four builds have too.</p></div>
 <div><h3>What real players show</h3><p>Some players come close to a changed build by themselves. Next to players close to the Solved build, and with the state of the match held fixed, their win rate was <b>${gap(N)}</b> points higher over all ${W.tested} heroes and <b>${gap(T)}</b> on ${these}. That is from about ${wtTimes(N.changed[1])} games close to a changed build and ${wtTimes(N.solved[1])} close to the Solved one, always by players the changed build was not made from. ${T.gap[0]>1.96*T.gap[1]?`${wtN==1?'This hero was':`These ${wtNum(wtN)} were`} picked with the same matches, so the second number is probably too good.`:'The second number is too uncertain to say much about them alone.'}</p>
 <h3>What we do not know</h3><ul style="margin:0;padding-left:20px"><li>How a whole changed build plays, since hardly anyone holds all of it. The numbers by hero add up what single items do. We take ${wtList(off,'and')} points off, because builds that people really use do better than the sum of their items.</li><li>What the changes do to the first ten minutes, although many of them change what you buy there. And what they do after 30:00.</li><li>Whether you like it. A build you know well can be worth more than 1 point.</li></ul></div></div></section>`}
document.querySelector('.top nav a[href="#method"]').insertAdjacentHTML('beforebegin','<a href="#worth-trying">Worth trying</a>');
function worth(r){
 if(r!='worth-trying'&&!r.startsWith('worth-trying-'))return false;
 document.querySelector('.top nav a[href="#worth-trying"]').setAttribute('aria-current','true');
 document.title='Worth trying, Deadlock Solved';
 let page;try{page=wtPage()}catch(e){console.error(e);page='<section class="band deep alley"><h1>Worth trying</h1><p>This part is not available right now. The builds on the <a href="#heroes">hero pages</a> are not affected.</p></section>'}
 $('view').innerHTML=page;
 // Straight to the hero on the first visit; Back returns to where the reader was.
 const seen=history.state&&history.state.page,at=!seen&&document.getElementById('wt-'+r.slice(13));if(at)setTimeout(()=>at.scrollIntoView(),0);
 return true}
function worthLink(h){
 const box=h&&W.heroes[h.id]&&document.querySelector('#view .head>div'),x=box&&W.heroes[h.id];
 if(box)box.insertAdjacentHTML('beforeend',`<div><a class="wt-link" href="#worth-trying-${slug(h.name)}">Worth trying, not proven: ${wtNum(x.changes.length)} change${x.changes.length>1?'s':''} to ${wtBuild(h,x.style)}</a></div>`)}
