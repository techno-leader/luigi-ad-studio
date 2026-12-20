const esc=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const state={}, view={}; let db=null, dict=null, me=null, activeMic=null, loaded=false; const mic={final:null,partial:null,state:null};
const SRCNAME={HR:"heyrav",EK:"Emil K.",HIG:"Apple HIG",ED:"Editors"};
function draw(c){const el=document.getElementById(c.id); if(!c.mock) return;
  el.querySelector(".cnv").innerHTML=M[c.mock](view[c.id]);
  el.querySelectorAll(".cnv [aria-label]:not([title])").forEach(b=>{if(b.tagName==="BUTTON")b.title=b.getAttribute("aria-label");});
  el.querySelectorAll(".views .seg button").forEach(b=>{const [k,v]=b.dataset.sw.split("=");b.setAttribute("aria-pressed",String((view[c.id][k]||b.dataset.def)===v));});}
function render(){
  const list=document.getElementById("list");
  for(const c of CARDS){
    view[c.id]={...(c.state||{})};
    const el=document.createElement("section"); el.className="card"+(c.final?" final":""); el.id=c.id;
    const sw=(c.switches||[]).map(s=>`<div class="row" style="flex-wrap:wrap"><span class="lbl">${esc(s.label)}</span><div class="seg" role="group" aria-label="${esc(s.label)}">${s.opts.map((o,i)=>`<button type="button" data-sw="${s.key}=${o[0]}" data-def="${(c.state&&c.state[s.key])||s.opts[0][0]}" aria-pressed="false">${esc(o[1])}</button>`).join("")}</div></div>`).join("");
    const mock=c.mock?`${sw?`<div class="views" style="display:flex;gap:20px;flex-wrap:wrap">${sw}</div>`:""}<div class="mock ${c.narrow?"narrow":""}" tabindex="0" role="group" aria-label="Mockup with example content"><div class="cnv"></div></div>`:"";
    const rules=c.rules?`<div><span class="lbl">Rules that shaped it</span><ul class="rules" style="margin-top:8px">${c.rules.map(r=>`<li><span class="src">${SRCNAME[r[0]]}</span><span>${r[1]}</span></li>`).join("")}</ul></div>`:"";
    const opts=c.opts?`<ul class="opts">${c.opts.map(o=>`<li class="${o[2]?"rec":""}"><b>${esc(o[0])}</b>${o[2]?' <span class="bd" style="margin-left:6px">Recommended</span>':""}<br>${esc(o[1])}</li>`).join("")}</ul>`:"";
    const picks=c.picks||VERDICT;
    el.innerHTML=`${c.was?`<span class="bd bd-line was">${esc(c.was)}</span>`:""}<h3>${esc(c.title)}</h3><p class="ask">${esc(c.ask)}</p>${mock}${rules}${opts}
      <div class="picks" role="group" aria-label="Your pick">${picks.map(p=>`<button type="button" class="b b-g b-lg" data-pick="${esc(p)}" aria-pressed="false">${esc(p)}</button>`).join("")}</div>
      <div class="note"><textarea id="ta_${c.id}" aria-label="Comment" placeholder="What should change? Type, or press Speak."></textarea><button type="button" class="b b-g b-lg mic" hidden>Speak</button></div>
      <div class="status" aria-live="polite"></div>`;
    list.appendChild(el);
    if(c.mock){
      draw(c);
      el.querySelectorAll(".views .seg button").forEach(b=>b.addEventListener("click",()=>{const [k,v]=b.dataset.sw.split("=");view[c.id][k]=v;draw(c);}));
      el.querySelector(".cnv").addEventListener("click",e=>{const t=e.target.closest("[data-set]"); if(!t) return; const [k,v]=t.dataset.set.split("="); view[c.id][k]=v; if(k==="mode")view[c.id].tab="notes"; draw(c);});
    }
    el.querySelectorAll(".picks button").forEach(b=>b.addEventListener("click",()=>{const cur=state[c.id]?.pick; save(c.id,{pick:cur===b.dataset.pick?null:b.dataset.pick});}));
    const ta=el.querySelector("textarea"); let t=null;
    ta.addEventListener("input",()=>{clearTimeout(t);t=setTimeout(()=>save(c.id,{comment:ta.value}),700);});
    const m=el.querySelector(".mic"); m.addEventListener("click",()=>toggleMic(c.id,m,ta));
  }
  paint();
}
function paint(){
  let done=0;
  for(const c of CARDS){
    const el=document.getElementById(c.id), s=state[c.id]||{};
    el.querySelectorAll(".picks button").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.pick===s.pick)));
    const ta=el.querySelector("textarea"); if(document.activeElement!==ta && activeMic!==c.id && s.comment!==undefined) ta.value=s.comment;
    if(s.pick && !c.final) done++;
  }
  const n=CARDS.filter(c=>!c.final).length;
  document.getElementById("progress").textContent=loaded?`${done} OF ${n} REVIEWED`:"LOADING YOUR SAVED PICKS…";
  const d=state[DECISION]?.pick;
  document.getElementById("barText").innerHTML=`${done}/${n} REVIEWED · GO-AHEAD: <b>${esc((d||"not given yet").toUpperCase())}</b>`;
}
async function save(id,patch){
  state[id]={...(state[id]||{}),...patch}; paint();
  const st=document.querySelector(`#${id} .status`);
  if(!db){st.textContent="NOT SAVED · SIGN IN TO CLAUDE.AI TO KEEP PICKS";return;}
  try{
    await db.doc("review/"+id).set({pick:state[id].pick||null,comment:state[id].comment||"",by:me||null,round:2,updatedAt:new Date().toISOString()});
    st.textContent="SAVED "+new Date().toLocaleTimeString([],{hour:"2-digit",minute:"2-digit"});
  }catch(e){st.textContent="COULD NOT SAVE ("+(e&&e.code||"error")+") · YOUR NOTE IS STILL HERE, TRY AGAIN";}
}
function toggleMic(id,btn,ta){
  if(!dict) return;
  if(activeMic===id){dict.stop().catch(()=>{});return;}
  if(activeMic){dict.stop().catch(()=>{});}
  activeMic=id; let committed=ta.value?ta.value.replace(/\s*$/," "):"";
  mic.final=({text})=>{if(activeMic!==id)return;committed+=text+" ";ta.value=committed;};
  mic.partial=({text})=>{if(activeMic!==id)return;ta.value=committed+text;};
  mic.state=({state:s})=>{if(activeMic!==id)return;
    if(s==="listening"){btn.setAttribute("aria-pressed","true");btn.textContent="Stop";}
    else if(s==="idle"){btn.setAttribute("aria-pressed","false");btn.textContent="Speak";activeMic=null;ta.value=ta.value.trim();save(id,{comment:ta.value});}};
  dict.start().catch(e=>{activeMic=null;btn.setAttribute("aria-pressed","false");btn.textContent="Speak";
    if(e&&e.code==="not_granted")document.querySelectorAll(".mic").forEach(m=>m.hidden=true);});
}
render();
(async()=>{
  const timer=setTimeout(()=>{if(!loaded){loaded=true;paint();document.getElementById("progress").textContent="PICKS COULD NOT LOAD · YOU CAN STILL REVIEW";}},10000);
  try{
    const user=await window.claude?.use?.("user"); if(user) me=await user.id().catch(()=>null);
    db=await window.claude?.use?.("db");
    if(db){
      db.collection("review").onSnapshot(snap=>{clearTimeout(timer);
        snap.docs.forEach(d=>{const v=d.data()||{}; state[d.id]={pick:v.pick||null,comment:v.comment||""};});
        loaded=true; paint();},()=>{clearTimeout(timer);loaded=true;paint();});
    } else {clearTimeout(timer);loaded=true;paint();document.getElementById("progress").textContent="SIGN IN TO CLAUDE.AI TO SAVE PICKS";}
    dict=await window.claude?.use?.("dictation");
    if(dict){dict.onFinal(x=>mic.final&&mic.final(x));dict.onPartial(x=>mic.partial&&mic.partial(x));dict.onState(x=>mic.state&&mic.state(x));
      document.querySelectorAll(".mic").forEach(m=>m.hidden=false);}
  }catch(e){clearTimeout(timer);loaded=true;paint();}
})();
