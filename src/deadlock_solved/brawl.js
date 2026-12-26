// Street Brawl. All of its look is in this file and brawl.css; the numbers come ready from brawl.py.
// It is put in front of route() in page.html, which calls brawl() and brawlLink().
const B=D.brawl,SB=['clearly better','leans better','about average','leans worse','clearly worse'];
const sbItem=i=>B.items[i]||item(i),sbIt=(i,end='')=>`<span class="it ${sbItem(i).s}">${esc(sbItem(i).n)}${end}</span>`;
const sbList=(a,end)=>a.map((i,k)=>sbIt(i,k<a.length-1?',':end||'')).join(' ');
const sbPic=i=>`<span class="pic">${icon(B.items[i]?'rare':'item',sbItem(i),sbItem(i).n)}</span>`;
// A row: item, worth, its error, how often taken, the same by Oracle+ players, worth on all heroes, early minus late, extra when enhanced, its error.
const sbRow=r=>({i:r[0],w:r[1],sd:r[2],liked:r[3],top:r[4],all:r[5],early:r[6],enh:r[7],esd:r[8]});
const sbSure=x=>{const z=x.sd?x.w/x.sd:0;return z>1.96?0:z>1?1:z>=-1?2:z>=-1.96?3:4};
const SBV=[['g','▲'],['gl','△'],['z','='],['bl','▽'],['b','▼']];
const sbTier=['Tier 1','Tier 2','Tier 3','Tier 4','Legendary'],sbTimes=x=>x<.095?'hardly ever':`${x.toFixed(1)}×`;
const sbPm=e=>`${sg(e.worth)} ± ${(1.96*e.sd).toFixed(1)}`;
const sbDays=`${day(B.run.since)} to ${day(B.run.until)}`,sbBy=Object.fromEntries(H.filter(h=>B.heroes[h.id]).map(h=>[slug(h.name)+'-brawl',h]));
let sbTab=0;
function sbLine(r,T,tier){
 const x=sbRow(r),v=SBV[sbSure(x)],more=[];
 if(x.early)more.push(`<em>${x.early>0?'does more in rounds 1 and 2':'does more from round 3 on'}</em>`);
 if(Math.abs(x.enh-T.enhanced.worth)>=1&&Math.abs(x.enh-T.enhanced.worth)>1.96*x.esd)more.push(`<em>enhanced ${sg(x.enh)}</em> (usual ${sg(T.enhanced.worth)})`);
 return`<li class="${sbItem(x.i).s}">${sbPic(x.i)}<b>${esc(sbItem(x.i).n)}</b><span class="n1 ${v[0]}" title="${SB[sbSure(x)].replace('leans','probably')} than the usual pick, 95% range ${sg(x.w-1.96*x.sd)} to ${sg(x.w+1.96*x.sd)}">${v[1]} ${sg(x.w)}</span><p>${tier?sbTier[T.tier-1]+' · ':''}± ${(1.96*x.sd).toFixed(1)} · taken ${sbTimes(x.liked)}${x.top==null?'':`, Oracle+ ${sbTimes(x.top)}`}${more.length?'<br>'+more.join(' · '):''}</p></li>`}
const sbKey=`<div class="legend"><span>▲ clearly better than the usual pick of that tier</span><span>△ probably better</span><span>= about the same</span><span>▽ probably worse</span><span>▼ clearly worse</span></div>`;
function sbRanking(tiers){
 return`<label for="sbfind" class="small dim">Offered something? Type a few letters to find it in any tier.</label><input id="sbfind" class="sb-find" placeholder="Find an item" autocomplete="off">
 <div class="sb-tabs" role="group" aria-label="Item tier">${tiers.map((T,j)=>`<button type="button" data-t="${j}">${sbTier[j]}<small>${T.items.length} items</small></button>`).join('')}</div><p class="key"><span class="weapon"><i></i>Gun</span><span class="vitality"><i></i>Vitality</span><span class="spirit"><i></i>Spirit</span></p><div id="sbrows"></div>`}
function sbDraw(tiers){
 const key=x=>x.toLowerCase().replace(/[^a-z0-9]/g,''),draw=()=>{const q=key($('sbfind').value);
  document.querySelectorAll('.sb-tabs button').forEach(b=>b.setAttribute('aria-pressed',!q&&b.dataset.t==sbTab));
  if(q){const hit=tiers.flatMap(T=>T.items.filter(r=>key(sbItem(r[0]).n).includes(q)).map(r=>sbLine(r,T,1)));$('sbrows').innerHTML=hit.length?`<ul class="sb-list">${hit.join('')}</ul><p class="dim small" style="margin-top:10px">Each number compares an item with the usual pick of its own tier.</p>`:`<p class="empty dim">No item called “${esc($('sbfind').value)}”.</p>`;return}
  const T=tiers[sbTab],cut=T.items.findIndex(r=>r[1]<0);
  $('sbrows').innerHTML=`<p style="margin:12px 0 0">${T.up?`A typical ${sbTier[sbTab]} item is worth <b>${sg(T.up.worth)}</b> more than a typical ${sbTier[sbTab-1]} item. `:''}The enhanced version of an item adds <b>${sg(T.enhanced.worth)}</b>.</p><ul class="sb-list">${T.items.map((r,k)=>(k==cut&&k?'<li class="cut">From here on: below the usual pick</li>':'')+sbLine(r,T)).join('')}</ul>`};
 document.querySelectorAll('.sb-tabs button').forEach(b=>b.onclick=()=>{sbTab=+b.dataset.t;$('sbfind').value='';draw()});$('sbfind').oninput=draw;draw()}
const sbMode=(h,on)=>`<nav class="mode" aria-label="Game mode"><a href="#${slug(h.name)}" ${on?'':'aria-current="page"'}>Normal mode</a><a href="#${slug(h.name)}-brawl" ${on?'aria-current="page"':''}>Street Brawl</a></nav>`;
function sbLean(L){
 const T=L.types,g=L.verdict,side=g.replace(/^\w+ /,''),big=Math.abs(L.gun_over_spirit.worth)>=.3;
 const over=k=>{const d=T.vitality.worth-T[k].worth,e=1.96*Math.hypot(T.vitality.sd,T[k].sd);return d>e?1:d<-e?-1:0},v=[over('weapon'),over('spirit')];
 const vit=v[0]>0&&v[1]>0?'<b>Vitality</b> items do even better than both on average.':v[0]<0&&v[1]<0?'Vitality items do worse than both on average.':v[0]>0?'Vitality items do better than gun items, but not clearly better than spirit items.':v[1]>0?'Vitality items do better than spirit items, but not clearly better than gun items.':'Vitality items are not clearly better than either.';
 return`Between a gun and a spirit item, ${g=='either'?'it makes no clear difference':`the <b>${side}</b> item is ${g.startsWith('clearly')?big?'':'slightly ':'probably '}better`} (${sg(Math.abs(L.gun_over_spirit.worth))} ± ${(1.96*L.gun_over_spirit.sd).toFixed(1)}). ${vit}`}
function sbGrid(h,way){
 const L=[...way.levels,[3,3,3,3]];
 return`<div class="sb-ap"><span class="h"></span>${L.map((x,k)=>`<span class="h">R${k+1}</span>`).join('')}${h.abilities.map((a,j)=>`<b>${abil(a).at?icon('spell',abil(a)):''}${esc(abil(a).n)}</b>`+L.map((x,k)=>`<span class="${!x[j]?'no':x[j]>(k?L[k-1][j]:0)?'new':''}">${x[j]||'–'}</span>`).join('')).join('')}</div>`}
function sbPoints(h,P){
 if(!P)return`<h2>Ability points</h2><p>Not enough data: too few players spend them the same way.</p>`;
 return`<h2>Ability points</h2><p>What to have once your points are spent before each round.</p>${sbGrid(h,P.best)}<p class="dim small">1 to 3 is the number of upgrades, and unlocking an ability gives the first one. Coloured where something is new. In round 5 there are points for everything. ${pc(P.best.share)} of ${n0(P.games)} games that reached round 4 went exactly this way${P.usual?'':', more than any other'}.</p>${P.usual?`<p>It wins ${sbPm(P.gain)} points more per round than the most common way, which ${pc(P.usual.share)} take:</p>${sbGrid(h,P.usual)}`:''}`}
function sbImbues(X){
 const rows=Object.entries(X.imbues).sort((a,b)=>b[1].n-a[1].n);
 return rows.length?`<h2>Which ability to imbue</h2><table><thead><tr><th>Item</th><th>Most common</th><th class="num">Share</th></tr></thead><tbody>${rows.map(([i,x])=>`<tr><td>${sbIt(i)}</td><td>${esc(abil(x.ability).n)}</td><td class="num">${pc(x.share)}</td></tr>`).join('')}</tbody></table>`:''}
function sbHero(h){
 const X=B.heroes[h.id],all=X.tiers.flatMap(T=>T.items.map(sbRow)),name=esc(h.name),own=all.filter(x=>x.all!=null&&x.liked>=.3).map(x=>({...x,d:x.w-x.all}));
 const fit=own.filter(x=>x.d>=1&&sbSure(x)<2).sort((a,b)=>b.d-a.d).slice(0,6),un=own.filter(x=>x.d<=-1&&sbSure(x)>2).sort((a,b)=>a.d-b.d).slice(0,6);
 const gem=all.filter(x=>x.liked<.8&&sbSure(x)==0&&x.w>=.7).sort((a,b)=>b.w-a.w).slice(0,6),trap=all.filter(x=>x.liked>1.2&&sbSure(x)==4&&x.w<=-.7).sort((a,b)=>a.w-b.w).slice(0,6);
 const group=(t,s,a)=>a.length?`<h3 style="margin-top:14px">${t}</h3><p>${sbList(a.map(x=>x.i),'.')}<br><span class="dim small">${s}</span></p>`:'';
 const best=T=>T.items.filter(r=>sbSure(sbRow(r))<2).slice(0,4).map(r=>r[0]);
 $('view').innerHTML=`<section class="band deep"><div class="head">${face(h)}<div><h1>${name}</h1><p class="dim" style="margin:6px 0 0">Street Brawl, ${n0(X.games)} games by players of all skill levels, ${sbDays}</p>${sbMode(h,1)}</div></div>
 <h2>Take these when you see them</h2><div class="sb-top">${X.tiers.map((T,j)=>`<div><b>${sbTier[j]}</b><span>${sbList(best(T))||'<span class="dim">no clear favourite yet</span>'}</span></div>`).join('')}</div><p style="margin:14px 0 0">${sbLean(X.lean)}</p></section>
 <section class="band"><h2>Every item, best first</h2><p>The number is how many points of round win chance an item adds in each round you hold it, next to the pick ${name} players usually make from that tier.</p>${sbKey}${sbRanking(X.tiers)}
 <p class="dim small" style="margin-top:12px">“Taken 2.0×” means twice as often as the average item of its tier. “Oracle+” is the same for the ${n0(X.strong_games)} of these games played by people we know to be Oracle or higher in ranked. ± is the 95% range.</p></section>
 <section class="band deep"><div class="two"><div>${sbPoints(h,X.points)}</div><div>${sbImbues(X)}</div></div></section>
 ${fit.length+un.length+gem.length+trap.length?`<section class="band"><h2>Worth knowing</h2><div class="two"><div>${group(`Better on ${name} than on other heroes`,'At least 1 point better than for the average hero.',fit)}${group(`Worse on ${name} than on other heroes`,'At least 1 point worse than for the average hero.',un)}</div><div>${group('Underrated','Clearly better than the usual pick, but taken less often than average.',gem)}${group('Overrated','Clearly worse than the usual pick, but taken more often than average.',trap)}</div></div></section>`:''}
 <section class="band ${fit.length+un.length+gem.length+trap.length?'deep':''}"><p style="margin:0">How these numbers are made, and how well they held up, is on the <a href="#brawl">Street Brawl page</a>.</p></section>`;
 sbDraw(X.tiers)}
function sbHome(){
 const C=B.checks,q=C.ours,s=C.ours_strong,lab=C.labels,known=Object.values(sbBy),close=Math.abs(s.gain-q.gain)<1.96*Math.hypot(s.sd,q.sd)&&s.sd<1;
 $('view').innerHTML=`<section class="band deep"><h1>Street Brawl</h1><p style="margin:14px 0 0">There is no shop in this mode. Before each round you pick one of three random items, three times. So instead of an item order, every hero gets a ranking: of what you are offered, take the item that stands highest.</p><p style="margin:12px 0 0">From ${n0(B.matches)} matches, ${sbDays}. <b>They come from players of all skill levels</b>, because Street Brawl has no ranks. What known Oracle+ players take is shown next to it.</p></section>
 <section class="band"><h2>Pick a hero</h2><div class="heroes">${known.map(h=>{const X=B.heroes[h.id],v=X.lean.verdict;return`<a class="hero" href="#${slug(h.name)}-brawl">${face(h)}<h3>${esc(h.name)}</h3><span class="dim small">${v=='either'||Math.abs(X.lean.gun_over_spirit.worth)<.3?'gun or spirit alike':(v.startsWith('leans')?'probably ':'')+(v.endsWith('gun')?'gun over spirit':'spirit over gun')}</span></a>`}).join('')}</div>${known.length<H.length?`<p class="dim small" style="margin-top:12px">Not enough data yet: ${H.filter(h=>!B.heroes[h.id]).map(h=>esc(h.name)).join(', ')}.</p>`:''}</section>
 <section class="band deep"><h2>Best items over all heroes</h2><p>For a hero you do not know, or when an item is new to you. The number is how many points of round win chance an item adds in each round it is held, next to the usual pick of its tier.</p>${sbKey}${sbRanking(B.tiers)}</section>
 <section class="band"><div class="two"><div><h2>What you are offered</h2><table class="sb-sets"><thead><tr><th>Before</th><th>First set</th><th>Second set</th><th>Third set</th></tr></thead><tbody>${B.drafts.map((d,k)=>`<tr><td>Round ${k+1}</td>${d.tiers.map((t,j)=>`<td><b>${sbTier[t-1]}</b>${d.rare[j]?`<br><span class="dim small">or ${sbTier[d.rare[j]-1]}</span>`:''}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
 <div><h2>Rules of thumb</h2><p><b>A higher tier usually wins.</b> ${B.tiers.map((T,j)=>T.up?`${sbTier[j]} over ${sbTier[j-1]}: ${sg(T.up.worth)}`:'').filter(Boolean).join('. ')}. Still, the best item of a tier often beats a poor one of the next.</p><p><b>Enhanced is worth a lot.</b> It adds ${B.tiers.map((T,j)=>T.items.length?`${sg(T.enhanced.worth)} in ${sbTier[j]}`:'').filter(Boolean).join(', ')}.</p><p><b>Add them up.</b> In Tier 3 an enhanced item at ${sg(-.4*B.tiers[2].enhanced.worth)} beats a normal one at ${sg(.4*B.tiers[2].enhanced.worth)}, because enhanced adds ${sg(B.tiers[2].enhanced.worth)} there.</p></div></div></section>
 <section class="band deep"><h2>How the lists are made</h2><div class="two"><div><h3>One model of every round</h3><p>It explains who wins a round from everything both teams have: heroes, the score so far, how good the players were in their other games, and all items of all eight players. An item’s number is what it adds when all of that is the same. It also counts that a team with the same score but better items is probably the weaker team. Win rates alone are never used.</p><h3>Hero by hero</h3><p>What an item does on this hero more or less than on others is worked out next. Where a hero rarely takes an item, its number stays close to what the item does for everybody.</p></div>
 <div><h3>All skill levels</h3><p>The game does not record a rank for these matches. ${n0(B.strong_players)} of the ${n0(B.players)} players are known to be Oracle or higher from our ranked matches. They played ${n0(B.strong_games)} of these Street Brawl games.${close?' The lists fit them as well as everybody else, see below.':''}</p><h3>What is not recorded</h3><p>We see what players took, but not the other two options or the rerolls. Matches with free event items are left out${B.run.event_hours?`, which is ${n0(B.run.event_hours)} hours of these days`:''}.</p></div></div></section>
 <section class="band"><h2>Do they hold up?</h2><p>We made the lists from the first 80% of the matches and looked at the last 20%.</p>
 <div class="facts"><div><b>${sg(q.gain)}</b>points of round win chance: players holding the best-rated fifth of items against the worst-rated fifth, with everything else equal (± ${(1.96*q.sd).toFixed(1)}). The lists had said ${sg(q.said)}.</div><div><b>${sg(s.gain)}</b>the same for known Oracle+ players (± ${(1.96*s.sd).toFixed(1)}).</div><div><b>${sg(C.win_rate.gain)}</b>for a list ranked by plain win rate, and ${sg(C.all_heroes.gain)} for one list for all heroes.</div><div><b>${pc(C.same_player.slope)}</b>of the effect is still there when each player is compared only with their own other games.${C.same_player.slope>.85?' So it is the item, not the player.':''}</div></div>
 <div class="two" style="margin-top:26px"><div><h3>What the signs turned out to mean</h3><table><thead><tr><th>We said</th><th>Later matches showed, per item</th></tr></thead><tbody>${Object.entries(lab).map(([k,e])=>`<tr><td><span class="v ${SBV[SB.indexOf(k)][0]}">${SBV[SB.indexOf(k)][1]} ${k.replace('leans','probably')}</span></td><td>${sbPm(e)}</td></tr>`).join('')}</tbody></table><p class="dim small" style="margin-top:8px">Against an item marked = about average.</p></div>
 <div>${C.halves.some(x=>x!=null)?`<h3>Two halves</h3><p>We also made each hero’s lists from two separate halves of the matches. How well they agree, where 1 is perfect: ${C.halves.map((x,j)=>x==null?'':`${sbTier[j]} ${x.toFixed(2)}`).filter(Boolean).join(', ')}.</p>`:''}<h3>A test that must show nothing</h3><p>What a player takes now cannot have changed the round before. It shows ${pc(Math.abs(C.round_before.slope))} of the effect there, so almost nothing.</p><h3>What this cannot tell you</h3><p>The numbers are averages over all enemies and all other items. An item that answers one hero in particular can be right even if it stands low.</p></div></div></section>`;
 sbDraw(B.tiers)}
const sbNav=document.querySelector('.top nav a[href="#method"]');sbNav.insertAdjacentHTML('beforebegin','<a href="#brawl">Street Brawl</a>');
let sbFoot;
function brawl(r){
 const h=sbBy[r],on=!!h||r=='brawl';sbFoot??=$('foot').innerHTML;
 $('foot').innerHTML=on?`<p>Data: deadlock-api.com, Street Brawl matches of all skill levels, ${sbDays}. Built ${day(B.built_at)}. Not affiliated with Valve.</p>`:sbFoot;
 if(!on)return false;
 document.querySelector('.top nav a[href="#brawl"]').setAttribute('aria-current','true');
 document.title=(h?h.name+' in ':'')+'Street Brawl, Deadlock Solved';h?sbHero(h):sbHome();return true}
function brawlLink(h){if(h&&B.heroes[h.id]){const box=document.querySelector('#view .head>div');if(box)box.insertAdjacentHTML('beforeend',sbMode(h,0))}}
