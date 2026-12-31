// Street Brawl. All of its look is in this file and brawl.css; the numbers come ready from brawl.py.
// It is put in front of route() in page.html, which calls brawl() and brawlLink().
const B=D.brawl,SB=['clearly better','leans better','about average','leans worse','clearly worse'],sbSay=k=>k=='about average'?'about the same as':k.replace('leans','probably')+' than';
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
// How good an item is, in words. By its number, so that the list and the words never disagree.
const SBBAND=['Great','Good','Fine','Skip'],sbBand=w=>{const r=Math.round(w*10)/10;return r>=1.5?0:r>=.5?1:r>-.5?2:3};
const sbTip=x=>`${sbItem(x.i).n} ${sg(x.w)} ± ${(1.96*x.sd).toFixed(1)}`;
const sbIcon=(x,cls='')=>`<button type="button" class="sb-ic ${sbItem(x.i).s} ${cls}" data-sb="${x.i}" title="${esc(sbTip(x))}" aria-label="${esc(sbTip(x))}">${sbPic(x.i)}</button>`;
const sbChip=x=>`<button type="button" class="sb-chip ${sbItem(x.i).s}" data-sb="${x.i}">${sbPic(x.i)}<b>${esc(sbItem(x.i).n)}</b><span class="${SBV[[0,2,2,2,4][sbSure(x)]][0]}">${sg(x.w)}<small>± ${(1.96*x.sd).toFixed(1)}</small></span></button>`;
// The whole list, all five tiers under each other. A tap on an item opens its card.
function sbRanking(tiers){
 return`<div class="sb-list">${tiers.map((T,j)=>{const rows=T.items.map(sbRow);return`<section class="sb-tier"><div><h3>${sbTier[j]}</h3><p><span>${rows.length} items</span><span>Enhanced ${sg(T.enhanced.worth)}</span>${T.up?`<span><b>${sg(T.up.worth)}</b> over ${sbTier[j-1]}</span>`:''}</p></div><div class="sb-words">${SBBAND.map((w,b)=>{const l=rows.filter(x=>sbBand(x.w)==b);return l.length?`<h4 class="b${b}">${w}</h4><div class="${b<3?'sb-chips':'sb-rest'}">${l.map(x=>b<3?sbChip(x):sbIcon(x)).join('')}</div>`:''}).join('')}</div></section>`}).join('')}</div>`}
// Every number is about one tier, so how do two tiers compare?
const sbTiers=tiers=>tiers.every(T=>!T.up||T.up.worth>1.96*T.up.sd)?'<b>Offered different tiers? The higher tier is usually better.</b>':'';
// What an item is worth next to a usual pick of the lowest tier, so that items of two tiers compare.
const sbTotal=(tiers,j,x)=>x.w+tiers.slice(0,j+1).reduce((s,T)=>s+(T.up?T.up.worth:0),0);
const sbKeyOf=x=>x.toLowerCase().replace(/[^a-z0-9]/g,'');
const sbSearch=label=>`<input id="sbfind" class="sb-find" type="search" placeholder="${label}" aria-label="${label}" autocomplete="off">`;
function sbCard(i,tiers,h){
 const j=tiers.findIndex(T=>T.items.some(r=>r[0]==i));if(j<0)return;
 const T=tiers[j],n=T.items.findIndex(r=>r[0]==i),x=sbRow(T.items[n]),im=h&&B.heroes[h.id].imbues[i],who=h?esc(h.name):'the average hero';
 const best=Object.values(sbBy).map(o=>({o,r:B.heroes[o.id].tiers.flatMap(T=>T.items).find(r=>r[0]==i)})).filter(b=>b.r&&sbSure(sbRow(b.r))==0).sort((a,b)=>b.r[1]-a.r[1]).slice(0,6);
 const line=(a,b)=>`<div><dt>${a}</dt><dd>${b}</dd></div>`;
 let d=$('sbcard');if(!d){d=document.createElement('dialog');d.id='sbcard';d.onclick=e=>{if(e.target==d||e.target.closest('a,.x'))d.close()};document.body.append(d)}
 d.setAttribute('aria-label',sbItem(i).n);
 d.innerHTML=`<div class="${sbItem(i).s}"><header>${sbPic(i)}<div><h2>${esc(sbItem(i).n)}</h2><p>${sbTier[j]}, number ${n+1} of ${T.items.length}</p></div><button type="button" class="x" aria-label="Close">×</button></header>
 <p><b>${SBBAND[sbBand(x.w)]} on ${who}.</b> ${sg(x.w)} ± ${(1.96*x.sd).toFixed(1)} points of round win chance next to the usual ${sbTier[j]} pick: ${sbSay(SB[sbSure(x)]).replace(/ (than|as)$/,'')}.</p>
 <dl>${line('Enhanced adds',`${sg(x.enh)} ± ${(1.96*x.esd).toFixed(1)}`)}${x.all==null?'':line('On the average hero',sg(x.all))}${line('Taken',`${sbTimes(x.liked)}${x.liked<.095?'':' the average'}`)}${x.top==null?'':line('Taken by Oracle+',`${sbTimes(x.top)}${x.top<.095?'':' the average'}`)}${x.early?line('Does more',x.early>0?'in rounds 1 and 2':'from round 3 on'):''}${im?line('Imbue on',`${esc(abil(im.ability).n)} (${pc(im.share)})`):''}</dl>
 ${best.length?`<h3>Best on</h3><div class="sb-faces">${best.map(b=>`<a href="#${slug(b.o.name)}-brawl" title="${esc(b.o.name)} ${sg(b.r[1])}" aria-label="${esc(b.o.name)} ${sg(b.r[1])}">${face(b.o)}<span>${sg(b.r[1])}</span></a>`).join('')}</div>`:''}</div>`;
 d.showModal()}
// Taps open cards; the search dims what does not fit.
function sbDraw(tiers,h){
 $('view').querySelectorAll('.sb-list [data-sb]').forEach(b=>b.onclick=()=>sbCard(b.dataset.sb,tiers,h));
 const f=$('sbfind'),box=$('sbhits');if(!h||!f)return;
 f.oninput=()=>{
  const q=sbKeyOf(f.value),fits=i=>sbKeyOf(sbItem(i).n).includes(q);
  $('view').querySelectorAll('.sb-list [data-sb]').forEach(b=>b.classList.toggle('no',!!q&&!fits(b.dataset.sb)));
  const hit=q?tiers.flatMap((T,j)=>T.items.map(sbRow).filter(x=>fits(x.i)).map(x=>({x,j,v:sbTotal(tiers,j,x)}))).sort((a,b)=>b.v-a.v):[];
  box.innerHTML=!q?'':hit.length?`<div class="sb-chips">${hit.slice(0,8).map(({x,j})=>sbChip(x).replace('</b>',`<small>${sbTier[j]}, ${SBBAND[sbBand(x.w)].toLowerCase()}</small></b>`)).join('')}</div>${hit.length>1?`<p class="dim small">Best first, with the tier counted in.${hit.length>8?` ${hit.length-8} more fit, type a few more letters.`:''}</p>`:''}`:`<p>No item called “${esc(f.value)}”.</p>`;
  box.querySelectorAll('[data-sb]').forEach(b=>b.onclick=()=>sbCard(b.dataset.sb,tiers,h))}}
const sbMode=(h,on)=>`<nav class="mode" aria-label="Game mode"><a href="#${slug(h.name)}" ${on?'':'aria-current="page"'}>Normal mode</a><a href="#${slug(h.name)}-brawl" ${on?'aria-current="page"':''}>Street Brawl</a></nav>`;
function sbLean(L){
 const g=L.verdict,side=g.replace(/^\w+ /,''),big=Math.abs(L.gun_over_spirit.worth)>=.3;
 const sure=x=>x.worth>1.96*x.sd?1:x.worth<-1.96*x.sd?-1:0,a=sure(L.vitality_over_gun),b=sure(L.vitality_over_spirit),two=['gun','spirit'];
 const vit=a+b==2?'<b>Vitality</b> items do even better than both on average.':a+b==-2?'Vitality items do worse than both on average.':a*b==-1?`Vitality items are in between: better than ${two[a>0?0:1]} items, worse than ${two[a>0?1:0]} items.`:!a&&!b?'Vitality items do about as well as both.':`Vitality items do ${a+b>0?'better':'worse'} than ${two[a?0:1]} items and about as well as ${two[a?1:0]} items.`;
 return`Between a gun and a spirit item, ${g=='either'?'it makes no clear difference':`the <b>${side}</b> item is ${g.startsWith('clearly')?big?'':'slightly ':'probably '}better`} (${sg(Math.abs(L.gun_over_spirit.worth))} ± ${(1.96*L.gun_over_spirit.sd).toFixed(1)}). ${vit}`}
function sbGrid(h,way){
 const L=[...way.levels,[3,3,3,3]];
 return`<div class="sb-ap"><span class="h"></span>${L.map((x,k)=>`<span class="h">R${k+1}</span>`).join('')}${h.abilities.map((a,j)=>`<b>${abil(a).at?icon('spell',abil(a)):''}${esc(abil(a).n)}</b>`+L.map((x,k)=>`<span class="${!x[j]?'no':x[j]>(k?L[k-1][j]:0)?'new':''}">${x[j]||'–'}</span>`).join('')).join('')}</div>`}
function sbPoints(h,P){
 if(!P)return`<h2>Ability points</h2><p>Not enough data: too few players spend them the same way.</p>`;
 return`<h2>Ability points</h2>${sbGrid(h,P.best)}<p class="dim small">What to have before each round. 1 to 3 is the number of upgrades, coloured where something is new.${P.usual?` It wins ${sbPm(P.gain)} points more per round than the most common way.`:''}</p>`}
const sbUsual=(h,P)=>P&&P.usual?fold('The most common ability points',`<p>${pc(P.usual.share)} of ${n0(P.games)} games that reached round 4 went this way, ${pc(P.best.share)} the better one above.</p>${sbGrid(h,P.usual)}`):'';
function sbImbues(X){
 const rows=Object.entries(X.imbues).sort((a,b)=>b[1].n-a[1].n);
 return rows.length?`<h2>Which ability to imbue</h2><ul class="flow">${rows.map(([i,x])=>`<li>${sbPic(i)}<i>→</i><span class="pic sp">${abil(x.ability).at?icon('spell',abil(x.ability),abil(x.ability).n):''}</span><p><b>${esc(sbItem(i).n)}</b><span>${esc(abil(x.ability).n)}, ${pc(x.share)}</span></p></li>`).join('')}</ul>`:''}
function sbHero(h){
 const X=B.heroes[h.id],all=X.tiers.flatMap(T=>T.items.map(sbRow)),name=esc(h.name),own=all.filter(x=>x.all!=null&&x.liked>=.3).map(x=>({...x,d:x.w-x.all}));
 const fit=own.filter(x=>x.d>=1&&sbSure(x)<2).sort((a,b)=>b.d-a.d).slice(0,6),un=own.filter(x=>x.d<=-1&&sbSure(x)>2).sort((a,b)=>a.d-b.d).slice(0,6);
 const gem=all.filter(x=>x.liked<.8&&sbSure(x)==0&&x.w>=.7).sort((a,b)=>b.w-a.w).slice(0,6),trap=all.filter(x=>x.liked>1.2&&sbSure(x)==4&&x.w<=-.7).sort((a,b)=>a.w-b.w).slice(0,6);
 const group=(t,s,a)=>a.length?`<h3 style="margin-top:14px">${t}</h3><p>${sbList(a.map(x=>x.i),'.')}<br><span class="dim small">${s}</span></p>`:'';
 const know=fit.length+un.length+gem.length+trap.length?fold('Worth knowing',`<div class="two"><div>${group(`Better on ${name} than on other heroes`,'At least 1 point better than for the average hero.',fit)}${group(`Worse on ${name} than on other heroes`,'At least 1 point worse than for the average hero.',un)}</div><div>${group('Underrated','Clearly better than the usual pick, but taken less often than average.',gem)}${group('Overrated','Clearly worse than the usual pick, but taken more often than average.',trap)}</div></div>`):'',im=sbImbues(X);
 $('view').innerHTML=`<section class="band deep first"><div class="head slim">${face(h)}<div><h1>${name}</h1><p class="dim">Street Brawl, ${n0(X.games)} games by players of all skill levels, ${sbDays}</p>${sbMode(h,1)}</div></div>
 <div class="sb-first"><div>${sbPoints(h,X.points)}</div><p>${sbLean(X.lean)}</p></div></section>
 <section class="band"><div class="sb-head"><h2>In a tier, take the one that stands highest</h2>${sbSearch('Offered something? Find it')}</div><div id="sbhits" role="status"></div><p class="dim small">${sbTiers(X.tiers)} Points of round win chance next to the usual pick of the same tier. Coloured where it is beyond luck. Tap an item for more.</p>${sbRanking(X.tiers)}</section>
 ${im?`<section class="band deep">${im}</section>`:''}
 <section class="band ${im?'':'deep'} folds">${know}${sbUsual(h,X.points)}${fold('What the numbers mean',`<p>An item’s number is how many points of round win chance it adds in each round you hold it, next to the pick ${name} players usually make from that tier. Great is +1.5 or more, Good +0.5 or more, Skip −0.5 or less. ± is the 95% range. “Enhanced” is what the enhanced version of an item adds, and “over ${sbTier[0]}” what a typical item of a tier adds over one of the tier below, so you can add them up.</p><p>“Taken 2.0×” means twice as often as the average item of its tier. “Oracle+” is the same for the ${n0(X.strong_games)} of these games played by people we know to be Oracle or higher in ranked.</p><p>How the numbers are made, and how well they held up, is on the <a href="#brawl">Street Brawl page</a>.</p>`)}</section>`;
 sbDraw(X.tiers,h)}
// Every hero in a row: what to level first, and the three best items of each tier. Faded: not clearly better than the usual pick.
const sbFirst=(h,P)=>P?h.abilities.map((a,j)=>({a,n:P.best.levels.reduce((s,l)=>s+l[j],0)})).sort((x,y)=>y.n-x.n).slice(0,3).map(x=>`<span class="pic sp" title="${esc(abil(x.a).n)}">${abil(x.a).at?icon('spell',abil(x.a),abil(x.a).n):''}</span>`).join(''):'';
function sbRows(known){
 const f=$('sbfind'),q=sbKeyOf(f?f.value:''),has=i=>sbKeyOf(sbItem(i).n).includes(q);
 const rows=known.map(h=>({h,X:B.heroes[h.id],me:sbKeyOf(h.name).includes(q)})).map(r=>({...r,top:r.X.tiers.map(T=>T.items.slice(0,3).map(sbRow))})).filter(r=>r.me||r.top.flat().some(x=>has(x.i)));
 $('sbrows').innerHTML=rows.length?`<div class="sb-hero sb-heads"><span>Hero</span><span>Most points in</span>${sbTier.map(t=>`<span>${t}</span>`).join('')}</div>${rows.map(({h,X,me,top})=>`<a class="sb-hero" href="#${slug(h.name)}-brawl"><span class="sb-who">${face(h)}<span><b>${esc(h.name)}</b><small>${n0(X.games)} games</small></span></span><span class="sb-max">${sbFirst(h,X.points)}</span>${top.map((l,j)=>`<span class="sb-three"><small>${sbTier[j]}</small>${l.map(x=>`<span class="sb-ic ${sbItem(x.i).s} ${q&&!me?has(x.i)?'':'no':sbSure(x)?'close':''}" role="img" title="${esc(sbTip(x))}" aria-label="${esc(sbItem(x.i).n)}">${sbPic(x.i)}</span>`).join('')}</span>`).join('')}</a>`).join('')}`:`<p class="empty dim">No hero, and no item in a hero’s best three, is called “${esc(f.value)}”.</p>`}
function sbHome(){
 const C=B.checks,firm=x=>1.96*x.sd<.15,shr=x=>`${Math.round(100*x.slope)}% ± ${Math.round(196*x.sd)}`,up=B.tiers.map(T=>T.up).filter(Boolean),q=C.ours,s=C.ours_strong,lab=C.labels,known=Object.values(sbBy),close=Math.abs(s.gain-q.gain)<1.96*Math.hypot(s.sd,q.sd)&&s.sd<1;
 $('view').innerHTML=`<section class="band deep alley"><h1>Street Brawl, best items first</h1><p style="margin:14px 0 0">The three best items of every tier for ${known.length} heroes. Pick a hero for the whole list. From ${n0(B.matches)} matches by players of <b>all skill levels</b>, ${sbDays}: Street Brawl has no ranks.</p>${sbSearch('Filter by hero or item')}</section>
 <section class="band"><div id="sbrows"></div><p class="dim small" style="margin-top:12px">Faded: not clearly better than the usual pick of that tier.${known.length<H.length?` Not enough data yet: ${H.filter(h=>!B.heroes[h.id]).map(h=>esc(h.name)).join(', ')}.`:''}</p></section>
 <section class="band deep"><h2>Best items over all heroes</h2><p class="dim small">Points of round win chance next to the usual pick of the same tier. Coloured where it is beyond luck. Tap an item to see who it is best on.</p>${sbRanking(B.tiers)}</section>
 <section class="band"><div class="two"><div><h2>What you are offered</h2><table class="sb-sets"><thead><tr><th>Before</th><th>First set</th><th>Second set</th><th>Third set</th></tr></thead><tbody>${B.drafts.map((d,k)=>`<tr><td>Round ${k+1}</td>${d.tiers.map((t,j)=>`<td><b>${sbTier[t-1]}</b>${d.rare[j]?`<br><span class="dim small">or ${sbTier[d.rare[j]-1]}</span>`:''}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
 <div><h2>Rules of thumb</h2><p><b>${up.every(x=>x.worth>1.96*x.sd)?'A higher tier usually wins.':'A higher tier.'}</b> ${B.tiers.map((T,j)=>T.up?`${sbTier[j]} over ${sbTier[j-1]}: ${sbPm(T.up)}`:'').filter(Boolean).join('. ')}. Still, the best item of a tier often beats a poor one of the next.</p><p><b>Enhanced is worth a lot.</b> It adds ${B.tiers.map((T,j)=>T.items.length?`${sbPm(T.enhanced)} in ${sbTier[j]}`:'').filter(Boolean).join(', ')}.</p><p><b>Add them up.</b> In Tier 3 an enhanced item at ${sg(-.4*B.tiers[2].enhanced.worth)} beats a normal one at ${sg(.4*B.tiers[2].enhanced.worth)}, because enhanced adds ${sg(B.tiers[2].enhanced.worth)} there.</p></div></div></section>
 <section class="band deep folds"><details><summary>How the lists are made</summary><div class="two"><div><h3>One model of every round</h3><p>It explains who wins a round from everything both teams have: heroes, the score so far, how good the players were in their other games, and all items of all eight players. An item’s number is what it adds when all of that is the same. It also counts that a team with the same score but better items is probably the weaker team. Win rates alone are never used.</p><h3>Hero by hero</h3><p>What an item does on this hero more or less than on others is worked out next. Where a hero rarely takes an item, its number stays close to what the item does for everybody.</p></div>
 <div><h3>All skill levels</h3><p>The game does not record a rank for these matches. ${n0(B.strong_players)} of the ${n0(B.players)} players are known to be Oracle or higher from our ranked matches. They played ${n0(B.strong_games)} of these Street Brawl games.${close?' The lists fit them as well as everybody else, see below.':''}</p><h3>What is not recorded</h3><p>We see what players took, but not the other two options or the rerolls. Matches with free event items are left out${B.run.event_hours?`, which is ${n0(B.run.event_hours)} hours of these days`:''}.</p></div></div></details>
 <details><summary>Do they hold up?</summary><p>We made the lists from the first 80% of the matches and looked at the last 20%.</p>
 <div class="facts"><div><b>${sg(q.gain)}</b>points of round win chance: players holding the best-rated fifth of items against the worst-rated fifth, with everything else equal (± ${(1.96*q.sd).toFixed(1)}). The lists had said ${sg(q.said)}.</div><div><b>${sg(s.gain)}</b>the same for known Oracle+ players (± ${(1.96*s.sd).toFixed(1)}).</div><div><b>${sg(C.win_rate.gain)}</b>for a list ranked by plain win rate, and ${sg(C.all_heroes.gain)} for one list for all heroes.</div><div><b>${shr(C.same_player)}</b>of the effect is still there when each player is compared only with their own other games.${firm(C.same_player)&&C.same_player.slope>.85?' So it is the item, not the player.':''}</div></div>
 <div class="two" style="margin-top:26px"><div><h3>What the signs turned out to mean</h3><table><thead><tr><th>We said</th><th>Later matches showed, per item</th></tr></thead><tbody>${Object.entries(lab).filter(([,e])=>e.sd>0).map(([k,e])=>`<tr><td><span class="v ${SBV[SB.indexOf(k)][0]}">${SBV[SB.indexOf(k)][1]} ${k.replace('leans','probably')}</span></td><td>${sbPm(e)}</td></tr>`).join('')}</tbody></table><p class="dim small" style="margin-top:8px">Against an item marked = about average.</p></div>
 <div>${C.halves.some(x=>x!=null)?`<h3>Two halves</h3><p>We also made each hero’s lists from two separate halves of the matches. How well they agree, where 1 is perfect: ${C.halves.map((x,j)=>x==null?'':`${sbTier[j]} ${x.toFixed(2)}`).filter(Boolean).join(', ')}.</p>`:''}<h3>A test that must show nothing</h3><p>What a player takes now cannot have changed the round before. It shows ${shr(C.round_before)} of the effect there${firm(C.round_before)&&Math.abs(C.round_before.slope)<.1?', so almost nothing':firm(C.round_before)?'':'. There are too few matches yet to tell'}.</p><h3>What this cannot tell you</h3><p>The numbers are averages over all enemies and all other items. An item that answers one hero in particular can be right even if it stands low.</p></div></div></details></section>`;
 $('sbfind').oninput=()=>sbRows(known);sbRows(known);sbDraw(B.tiers)}
const sbNav=document.querySelector('.top nav a[href="#method"]');sbNav.insertAdjacentHTML('beforebegin','<a href="#brawl">Street Brawl</a>');
let sbFoot;
function brawl(r){
 const h=sbBy[r],on=!!h||r=='brawl';if($('sbcard'))$('sbcard').close();sbFoot??=$('foot').innerHTML;
 $('foot').innerHTML=on?`<p>Data: deadlock-api.com, Street Brawl matches of all skill levels, ${sbDays}. Built ${day(B.built_at)}. Not affiliated with Valve.</p>`:sbFoot;
 if(!on)return false;
 document.querySelector('.top nav a[href="#brawl"]').setAttribute('aria-current','true');
 document.title=(h?h.name+' in ':'')+'Street Brawl, Deadlock Solved';h?sbHero(h):sbHome();return true}
function brawlLink(h){if(h&&B.heroes[h.id]){const box=document.querySelector('#view .head>div');if(box)box.insertAdjacentHTML('beforeend',sbMode(h,0))}}
