'use strict'
const $=s=>document.querySelector(s)
const $$=s=>[...document.querySelectorAll(s)]
const repo='https://github.com/davegoldblatt/corpus-dark-matter'
const median=a=>a.slice().sort((a,b)=>a-b)[a.length>>1]
const distance=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y)
const T=DATA.towns, byId=Object.fromEntries(T.map(t=>[t.id,t]))
const W=WORDS
for(const e of $$('[data-w]'))e.textContent=W[e.dataset.w]
for(const e of $$('[data-git]'))e.href=repo+e.dataset.git
document.title=W.title
$('meta[name=description]').content=W.intro+' '+W.verdict
function issueLink(id,title,body){
 $(id).href=repo+'/issues/new?'+new URLSearchParams({title,body})
}
issueLink('#evidence','Evidence for Purušhaddum','Source, edition and line numbers\n\nWhat does the passage establish?\n\nOrigin, destination and date\n\nHow is this independent of earlier evidence?\n\nAlternative reading or reason for doubt\n\nPlease omit coordinates and sensitive site details.')
issueLink('#algorithm','An alternative model for the 15-town test','Reproduction instructions and code link\n\nWhat information was withheld?\n\nPaired changes and coverage across all 15 towns\n\nHow sensitive is the result to Šalatuwar?\n\nPlease omit coordinates and sensitive site details.')
$$('a[href^=https]').forEach(a=>{a.target='_blank';a.rel='noopener noreferrer'})
function toggleNav(on){
 $('#navigation').classList.toggle('open',on)
 $('.menu').setAttribute('aria-expanded',on)
}
$('.menu').onclick=()=>toggleNav(!$('#navigation').classList.contains('open'))
document.addEventListener('click',e=>{if(!e.target.closest('.menu'))toggleNav(false)})
document.addEventListener('keydown',e=>{if(e.key==='Escape')toggleNav(false)})
$('#ticks').innerHTML=Array.from({length:180},(_,i)=>'<path stroke-width="'+(i%5?0.65:1.1)+'" d="M0-233V-'+(i%15?i%5?229:224:218)+'" transform="rotate('+i*2+')"/>').join('')
$('#diamonds').innerHTML=Array.from({length:8},(_,i)=>'<path fill="#efc888" d="M0-241L4-233 0-225-4-233Z" transform="rotate('+i*45+')"/>').join('')
$('#atlasPoints').innerHTML=['Salatuwar','Wahsusana','Ulama','Kanes','Hurama','Timelkiya','Hattus','Zimishuna'].map(id=>{
 const {x,y,name}=byId[id]
 return '<g transform="translate('+(x+100)+' '+(y+100)+')"><circle r="10" fill="#041d28" stroke="#e0bd84" opacity=".83"/><circle r="4" fill="#ffda9a"/><text y="-17" text-anchor="middle">'+name+'</text></g>'
}).join('')
const scenarioLabels=[W.base,W.dropS,W.dropU,W.recount]
$('#anchors').innerHTML=scenarioLabels.map((name,i)=>'<button data-n="'+i+'">'+name+'</button>').join('')
$('#weightBars').innerHTML=[W.west,W.center,W.east].map(name=>'<div class="meter"><div class="meterhead"><span>'+name+'</span><strong></strong></div><div class="track"><span></span></div></div>').join('')
function showWest(n){
 $$('#anchors button').forEach((button,i)=>button.setAttribute('aria-pressed',i===n))
 $('#weightLabel').textContent=scenarioLabels[n]
 $$('.meter').forEach((meter,i)=>{
  const score=DATA.cases[n][i]
  meter.querySelector('strong').textContent=score<.005?'<0.01%':score.toFixed(2)+'%'
  meter.querySelector('.track span').style.width=score+'%'
 })
}
$('#anchors').onclick=e=>{if(e.target.tagName==='BUTTON')showWest(+e.target.dataset.n)}
showWest(0)
function showModel(mode){
 $$('#modelChoice button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.model===mode))
 const pairs=T.map(t=>{const a=t.scores[mode+'_A_error_km'],b=t.scores[mode+'_B_error_km'];return {a,b,delta:a-b,name:t.name}}).sort((a,b)=>b.delta-a.delta)
 const km=d=>d.toFixed(2)+' km'
 $('#medianA').textContent=km(median(pairs.map(p=>p.a)))
 $('#medianB').textContent=km(median(pairs.map(p=>p.b)))
 $('#paired').textContent=km(median(pairs.map(p=>p.delta)))
 const size=Math.max(...pairs.map(p=>Math.abs(p.delta)))
 const loss=Math.max(...pairs.map(p=>-p.delta))
 const bottom=loss/(loss+size)*88+6
 const base=document.getElementById('pairs')
 base.style.background='linear-gradient(0deg,transparent '+bottom+'%,#bed1da65 '+bottom+'% '+(bottom+.6)+'%,transparent '+(bottom+.6)+'%)'
 base.replaceChildren()
 for(const p of pairs){
  const b=document.createElement('button')
  const msg=p.name+' · '+km(p.a)+' / '+km(p.b)
  b.setAttribute('aria-label',msg)
  b.title=msg
  const seg=document.createElement('i')
  seg.style.height='max(2px,'+(Math.abs(p.delta)*88/(size+loss))+'%)'
  seg.style.bottom=bottom+'%'
  if(p.delta<0){seg.style.top=100-bottom+'%';seg.className='loss'}
  if(p.delta===0)seg.style.background='#9cb1b8'
  b.append(seg)
  b.onfocus=b.onpointerenter=b.onclick=()=>{
   for(const el of base.children)el.setAttribute('aria-pressed',el===b)
   $('#pairInfo').innerHTML='<b>'+p.name+'</b><span>'+km(p.a)+' / '+km(p.b)+'</span><span>'+(p.delta>0?'+':'')+km(p.delta)+'</span>'
  }
  base.append(b)
 }
 base.firstElementChild.onclick()
}
$('#modelChoice').onclick=e=>{if(e.target.dataset.model)showModel(e.target.dataset.model)}
showModel('joint_grid')
function calc(){
 const n=$('#target').valueAsNumber,d=$('#control').valueAsNumber
 if(!Number.isInteger(n)||!Number.isInteger(d)||n<1||d<2||n>365||d>365){
  $('#outcome').textContent='Enter whole travel days from 1 to 365, with at least 2 for the control.'
  return
 }
 const lo=(n-1)/(d+1),hi=(n+1)/(d-1)
 const verdict=km=>{
  const live=DATA.times.filter(o=>o.km===km&&o.lo<=hi&&o.hi>=lo)
  return live.length===2?W.both:live.length===0?W.neither:live[0].zone==='west'?W.westOnly:W.centralOnly
 }
 $('#outcome').innerHTML='<b>50 km · </b>'+verdict(50)+'<small>75 km · '+verdict(75)+'</small><small>Ratio '+lo.toFixed(2)+'–'+hi.toFixed(2)+'</small>'
}
$('.fields').oninput=calc
calc()
