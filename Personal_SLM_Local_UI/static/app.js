const form=document.getElementById('chatForm');
const input=document.getElementById('question');
const messages=document.getElementById('messages');
const welcome=document.getElementById('welcome');
const chatArea=document.getElementById('chatArea');
const sendButton=form.querySelector('.send');

function addMessage(text,who,meta=''){
  welcome.style.display='none';
  const wrap=document.createElement('div');wrap.className='message '+who;
  const avatar=document.createElement('div');avatar.className='avatar';avatar.textContent=who==='user'?'You':'✦';
  const body=document.createElement('div');
  const bubble=document.createElement('div');bubble.className='bubble';bubble.textContent=text;body.appendChild(bubble);
  if(meta){const m=document.createElement('div');m.className='meta';m.textContent=meta;body.appendChild(m)}
  wrap.append(avatar,body);messages.appendChild(wrap);chatArea.scrollTop=chatArea.scrollHeight;return wrap;
}

async function sendQuestion(q){
  if(!q.trim()||sendButton.disabled)return;
  addMessage(q.trim(),'user');input.value='';input.style.height='auto';
  const pending=addMessage('Thinking…','assistant');
  sendButton.disabled=true;sendButton.textContent='…';
  try{
    const res=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q.trim()})});
    if(!res.ok)throw new Error('Request failed');
    const data=await res.json();
    pending.querySelector('.bubble').textContent=data.answer||'No answer returned.';
    const meta=[data.source?`Matched field: ${data.source}`:'No matching resume field',data.verified||''].filter(Boolean).join(' · ');
    if(meta){const m=document.createElement('div');m.className='meta';m.textContent=meta;pending.lastElementChild.appendChild(m)}
  }catch(e){pending.querySelector('.bubble').textContent='Could not connect to the local SLM server. Please check that the app is running, then try again.'}
  finally{sendButton.disabled=false;sendButton.textContent='↑';input.focus();chatArea.scrollTop=chatArea.scrollHeight;}
}
function newConversation(){messages.innerHTML='';welcome.style.display='block';input.value='';input.style.height='auto';input.focus();}
form.addEventListener('submit',e=>{e.preventDefault();sendQuestion(input.value)});
input.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();form.requestSubmit()}});
input.addEventListener('input',()=>{input.style.height='auto';input.style.height=Math.min(input.scrollHeight,150)+'px'});
document.querySelectorAll('.suggestion').forEach(b=>b.addEventListener('click',()=>sendQuestion(b.querySelector('span:nth-child(2)')?.textContent||b.textContent)));
document.getElementById('newChat').addEventListener('click',newConversation);
document.getElementById('mobileNewChat').addEventListener('click',newConversation);
fetch('/api/status').then(r=>{if(!r.ok)throw new Error('Status unavailable');return r.json()}).then(s=>{document.getElementById('modelMeta').textContent=`${s.model} · ${s.device} · ${s.fields} fields`}).catch(()=>{document.getElementById('modelMeta').textContent='Model status unavailable'});
