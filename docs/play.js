'use strict'
const play=$('#game'), atlas=$('#atlas'), panel=$('#panel'), storeKey='lost-cities-game-v1'
const order=['Hurama','Ulama','Wahsusana','Timelkiya','Samuha','Hattus','Malitta','Hanaknak','Mamma','Karahna','Salatuwar','Unipsum','Zimishuna','Tapaggas','Kanes']
const scaleMarkers={Hanaknak:[-15,11,'end'],Hattus:[-12,-16,'end'],Hurama:[15,-13,'start'],Kanes:[-12,29,'end'],Karahna:[15,-6,'start'],Malitta:[15,19,'start'],Mamma:[0,32,'middle'],Salatuwar:[0,-17,'middle'],Samuha:[14,14,'start'],Tapaggas:[12,-18,'start'],Timelkiya:[0,32,'middle'],Ulama:[-14,15,'end'],Unipsum:[-14,5,'end'],Wahsusana:[-12,-13,'end'],Zimishuna:[-15,-7,'end']}
const clamp=(n,l,h)=>Math.min(h,Math.max(l,n))
const km=n=>n.toFixed(1)+' km'
function loadPlayer(){
 try{
  const s=JSON.parse(localStorage.getItem(storeKey))
  if(s&&s.round>=0&&s.round<=15&&Number.isInteger(s.round)&&Array.isArray(s.guesses)&&s.guesses.length>=s.round&&s.guesses.length<=Math.min(s.round+1,15)&&s.guesses.every(p=>Number.isFinite(p.x)&&Number.isFinite(p.y)))return s
 }catch{}
 return {round:0,guesses:[]}
}
let player=loadPlayer(),pin=null,zoom=1,cx=400,cy=240,drag=null,selected=null
const gameTown=()=>byId[order[player.round]]
const locked=()=>Boolean(player.guesses[player.round])
function persist(){
 try{localStorage.setItem(storeKey,JSON.stringify(player))}catch{}
 $('#start').textContent=player.round===15?W.finishTitle:player.round||locked()?W.resume:W.start
}
function grade(i){
 const town=byId[order[i]],p=player.guesses[i],a=distance(p,town),b=distance(town.weighted,town)
 return {town,p,a,b,win:Math.round(a*10)<Math.round(b*10)?1:Math.round(a*10)===Math.round(b*10)?0:-1}
}
function layerOut(){
 const vw=1000/zoom,vh=680/zoom
 cx=clamp(cx,-100+vw/2,900-vw/2)
 cy=clamp(cy,-100+vh/2,580-vh/2)
 atlas.setAttribute('viewBox',[cx-vw/2,cy-vh/2,vw,vh].join(' '))
 $('.scale').style.width=100*Math.min(atlas.clientWidth/vw,atlas.clientHeight/vh)+'px'
 $('#zoomIn').disabled=zoom>=3
 $('#zoomOut').disabled=zoom<=1
}
function changeZoom(z){
 zoom=clamp(z,1,3)
 const p=pin||selected&&byId[selected]||{x:400,y:240}
 cx=p.x;cy=p.y
 layerOut()
}
$('#zoomIn').onclick=()=>changeZoom(zoom+.5)
$('#zoomOut').onclick=()=>changeZoom(zoom-.5)
$('#layers').onclick=()=>{
 const lines=$('#relief').getAttribute('href')==='relief-wide.webp'
 $('#relief').setAttribute('href',lines?'lines-wide.webp':'relief-wide.webp')
 $('#layers').setAttribute('aria-pressed',lines)
}
const symbol=(name)=>'<svg aria-hidden="true"><use href="#'+name+'"/></svg>'
function markers(){
 const t=gameTown(),reveal=locked()
 let out=''
 for(const other of T){
  if(t===other)continue
  const {name,id,x,y}=other
  const link=t.links.find(r=>r.id===id),illuminate=selected===id
  const [dx,dy,align]=scaleMarkers[id]
  out+='<g class="town '+(link?'trade ':'')+(illuminate?'focused':'')+'" transform="translate('+x+' '+y+')">'
  if(link)out+='<circle r="'+(illuminate?22:11+Math.sqrt(link.total)*1.5)+'" stroke-width="'+(illuminate?3:1.3)+'" class="ring"/>'
  out+='<circle r="'+(link?6:4)+'"/><text x="'+dx+'" y="'+dy+'" text-anchor="'+align+'">'+name+'</text></g>'
 }
 $('#points').innerHTML=out
 const d=$('#pred')
 if(!reveal){
  d.innerHTML=pin?'<g class="guessPin" transform="translate('+pin.x+' '+pin.y+')"><path d="M0 0C-4-8-17-15-17-28a17 17 0 0 1 34 0C17-15 4-8 0 0Z"/><circle cy="-27" r="6" fill="#142d37" stroke="none"/></g>':''
  return
 }
 const g=grade(player.round)
 const segment=(a,b,color,w=2,dash='')=>'<path d="M'+a.x+' '+a.y+'L'+b.x+' '+b.y+'" stroke="'+color+'" stroke-width="'+w+'" stroke-dasharray="'+dash+'"/>'
 d.innerHTML=t.links.map(v=>segment(t,byId[v.id],'#ffd08999',1+Math.sqrt(v.total))).join('')+
  segment(g.p,t,'#f6c176',3,'6 4')+segment(t.weighted,t,'#8ce1ff',3,'6 4')+
  '<g stroke="#06202b" stroke-width="2.4"><circle cx="'+g.p.x+'" cy="'+g.p.y+'" r="10" fill="#ffc578"/><rect x="'+(t.weighted.x-8)+'" y="'+(t.weighted.y-8)+'" width="16" height="16" fill="#8ce1ff" transform="rotate(45 '+t.weighted.x+' '+t.weighted.y+')"/><circle cx="'+t.x+'" cy="'+t.y+'" r="14" fill="none" stroke="#fff"/><circle cx="'+t.x+'" cy="'+t.y+'" r="7.5" fill="white"/></g>'
}
function toLocal(e){
 const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(atlas.getScreenCTM().inverse())
 return {x:p.x,y:p.y}
}
function place(p){
 if(locked()||player.round===15)return
 pin={x:clamp(Math.round(p.x/10)*10,-100,900),y:clamp(Math.round(p.y/10)*10,-100,580)}
 selected=null
 $('#lock').disabled=false
 $('#prompt').textContent=W.afterPin
 $$('.partner').forEach(b=>b.setAttribute('aria-pressed',false))
 markers()
}
atlas.addEventListener('pointerdown',e=>{
 if(e.button!==0||drag)return
 drag={id:e.pointerId,x:e.clientX,y:e.clientY,cx,cy,move:false}
 atlas.setPointerCapture(e.pointerId)
})
atlas.addEventListener('pointermove',e=>{
 if(!drag||e.pointerId!==drag.id)return
 const vx=e.clientX-drag.x,vy=e.clientY-drag.y
 if(Math.hypot(vx,vy)>6)drag.move=true
 if(drag.move&&zoom>1){
  const r=atlas.getScreenCTM().a
  cx=drag.cx-vx/r;cy=drag.cy-vy/r;layerOut()
 }
})
atlas.onpointercancel=()=>{drag=null}
atlas.onpointerup=e=>{
 if(!drag||e.pointerId!==drag.id)return
 if(!drag.move||zoom===1){
  const p=toLocal(e)
  if(p.x>=-100&&p.x<=900&&p.y>=-100&&p.y<=580)place(p)
 }
 drag=null
}
atlas.onkeydown=e=>{
 const v={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key]
 if(v){
  e.preventDefault()
  if(locked())return
  const p=pin||{x:400,y:240},d=e.shiftKey?50:10
  place({x:p.x+d*v[0],y:p.y+d*v[1]})
  if(zoom>1){cx=pin.x;cy=pin.y;layerOut()}
  $('#prompt').textContent=W.afterPin+' '+(pin.x+100)+' km E, '+(580-pin.y)+' km N'
 }else if(e.key==='Enter'||e.key===' '){
  e.preventDefault()
  if(e.repeat)return
  if(locked())advance()
  else if(pin)lockPin()
  else place({x:400,y:240})
 }
}
function aside(){
 const t=gameTown()
 if(locked()){
  const {win,a,b}=grade(player.round)
  panel.innerHTML='<div class="answerHead"><span class="white dot"></span>'+W.answer+'</div><h2>'+t.name+'</h2><p class="judgment" role="status">'+(win>0?W.win:win<0?W.lose:W.tie)+'</p>'+
   '<div class="scoreline"><span><i class="dot yours"></i>'+W.you+'</span><strong>'+km(a)+'</strong></div><div class="scoreline"><span><i class="dot theirs"></i>'+W.model+'</span><strong>'+km(b)+'</strong></div>'+
   '<button id="next" class="btn primary">'+(player.round===14?'View results':W.next)+'</button><p class="small">'+W.proxyNote+'</p><button class="restart">'+W.reset+'</button>'
  $('#next').onclick=advance
 }else{
  panel.innerHTML='<h2>'+W.partners+'</h2><p class="tip" aria-live="polite" id="prompt">'+(pin?W.afterPin:W.beforePin)+'</p><div class="partnerList">'+
    t.links.map(l=>'<button class="partner" data-town="'+l.id+'" aria-pressed="false"><span>'+byId[l.id].name+'</span><i><i style="width:'+Math.max(4,100*l.total/t.links[0].total)+'%"></i></i><strong>'+l.total+'</strong></button>').join('')+
   '</div><p class="small partnerNote" id="detail">'+W.connectionsHelp+'</p><button class="btn primary" id="lock" '+(pin?'':'disabled')+'>'+symbol('pin')+W.guess+'</button><details '+(!player.round?'open':'')+'><summary>'+W.howTitle+'</summary><p class="small">'+W.how+' '+W.proxyNote+'</p></details>'+(player.round?'<button class="restart">'+W.reset+'</button>':'')
  $('#lock').onclick=lockPin
  $$('.partner').forEach(b=>b.onclick=()=>{
   const id=b.dataset.town
   selected=selected===id?null:id
   const l=t.links.find(r=>r.id===selected)
   $('#detail').textContent=l?byId[selected].name+' · '+l.in+' inbound, '+l.out+' outbound from the hidden town.':W.connectionsHelp
   $$('.partner').forEach(bt=>bt.setAttribute('aria-pressed',bt.dataset.town===selected))
   if(selected&&zoom>1){cx=byId[selected].x;cy=byId[selected].y;layerOut()}
   markers()
  })
 }
 if($('.restart'))$('.restart').onclick=reset
 panel.scrollTop=0
}
function lockPin(){
 if(locked()||!pin)return
 player.guesses.push({...pin})
 selected=null;pin=null;changeZoom(1)
 render()
 $('#next').focus({preventScroll:true})
}
function advance(){
 if(!locked())return
 player.round++
 pin=null;selected=null;zoom=1;drag=null
 render()
 if(player.round<15)atlas.focus({preventScroll:true})
}
function reset(){
 if(player.guesses.length&& !confirm(W.restartPrompt))return
 player={round:0,guesses:[]};pin=null;selected=null;zoom=1
 render()
}
function finalScore(){
 const rounds=order.map((_,i)=>grade(i)),wins=rounds.filter(r=>r.win>0).length
 const me=km(median(rounds.map(r=>r.a))),them=km(median(rounds.map(r=>r.b)))
 $('#summary').innerHTML='<h2>'+W.finishTitle+'</h2><p>'+W.finishDesc+'</p><div class="lineTop"><div><span>Wins</span><strong>'+wins+' / 15</strong></div><div><span>Your median</span><strong>'+me+'</strong></div><div><span>Model median</span><strong>'+them+'</strong></div></div><div class="actions"><button class="btn primary" id="copyScore">'+symbol('link')+W.share+'</button><button id="again" class="btn ghost">'+W.reset+'</button><a href="#case" class="btn ghost">'+W.secondary+'</a></div><p class="small">'+W.proxyNote+'</p>'+
 '<div class="summaryRow"><strong>Town</strong><span>You</span><span>Model</span></div>'+rounds.map(g=>'<div class="summaryRow"><span>'+g.town.name+'</span><span class="'+(g.win>0?'won':'')+'">'+km(g.a)+'</span><span class="'+(g.win<0?'won':'')+'">'+km(g.b)+'</span></div>').join('')
 $('#copyScore').onclick=async e=>{
  const msg=W.title+' · '+wins+'/15 wins. My median miss was '+me+' against '+them+' on the 10 km grid. '+'https://davegoldblatt.github.io/corpus-dark-matter/'
  try{await navigator.clipboard.writeText(msg);$('#copyScore').textContent=W.shared}
  catch{window.prompt(W.share,msg)}
 }
 $('#again').onclick=reset
 play.scrollTop=0
}
function render(){
 persist()
 const done=player.round===15
 $('#playing').hidden=done;$('#summary').hidden=!done
 $('#round').textContent=done?W.finishTitle:W.round+' '+(player.round+1)+' / 15'
 $('#progress').innerHTML=order.map((_,i)=>'<i class="'+(i<player.guesses.length?['orange','draw','green'][grade(i).win+1]:i===player.round?'current':'')+'"></i>').join('')
 if(done){finalScore();return}
 aside();markers();layerOut()
 play.scrollTop=0
}
function gameHash(){
 if(location.hash==='#play'){
  if(!play.open)play.showModal()
  render()
 }else if(play.open){play.close();if(location.hash)document.getElementById(location.hash.slice(1))?.scrollIntoView()}
}
function end(){play.close();history.replaceState(null,'',location.pathname+location.search)}
$('#closeGame').onclick=end
play.oncancel=e=>{e.preventDefault();end()}
window.addEventListener('hashchange',gameHash)
window.addEventListener('resize',()=>{if(play.open&&player.round<15)layerOut()})
persist()
gameHash()
