/* The HTML owns layout and interaction. This adapter supplies its message objects. */
let currentEpoch = null;
let booted = false;
let privacyGeneration = 0;
let animation = 0;
let assistantName = '', connection = 'connecting', previousName = '', needsName = false;
let proofSequence=0;
async function showProof(mid,label,previewRequest) {
  const modal=el('proofDialog'), body=el('proofBody'), seq=++proofSequence;
  const sid=chats[active].sid, epoch=currentEpoch;
  el('proofTitle').textContent=label ? label+' · 原文' : '本轮核对的记忆';
  body.textContent='正在读取…';
  if(!modal.open)modal.showModal();
  try {
    const response=(Number.isSafeInteger(mid) && mid>0) || previewRequest
      ? await api('settings/reply-sources',{session:sid,epoch,id:mid,label,preview_request:previewRequest}) : {records:[]};
    if(seq!==proofSequence || !modal.open || sid!==chats[active].sid || epoch!==currentEpoch)return;
    body.replaceChildren();
    for(const record of response.records){
      const title=document.createElement('h3');title.textContent=record.label;body.append(title);
      for(const source of record.sources){
        const p=document.createElement('p');p.textContent=source.text || source.quote;body.append(p);
      }
    }
    if(!response.records.length)body.textContent='来源已不可查看。';
  } catch(error){if(seq===proofSequence && modal.open)body.textContent=error.message}
}
el('proofDialog').addEventListener('close',()=>{proofSequence++;el('proofBody').replaceChildren()});
document.addEventListener('click',event=>{
  const button=event.target.closest('[data-citation]');
  if(!button)return;
  event.stopPropagation();
  const ref=button.closest('foreignObject')?.dataset.do?.slice(6);
  showProof(ref?.startsWith('m:')?Number(ref.slice(2)):null,button.dataset.citation,
    ref?.startsWith('p:')?ref.slice(2):undefined);
},true);
document.addEventListener('keydown',event=>{
  if(event.target.closest('[data-citation]') && ['Enter',' '].includes(event.key)){
    event.preventDefault();event.stopPropagation();event.target.click();
  }
},true);

function updateHero() {
  const name = assistantName || '助手', chat = chats[active];
  const hour = new Date().getHours();
  const greeting = hour < 6 ? '夜深了' : hour < 11 ? '早上好' : hour < 14 ? '中午好' : hour < 18 ? '下午好' : '晚上好';
  const status = connection==='error' ? '服务异常' : connection==='offline' ? '离线' :
    connection==='connecting' ? '连接中' : chat?.busy || chat?.pending.size ? '思考中' : greeting;
  const title = el('heroName');
  if (!title) return;
  title.textContent = name;
  title.removeAttribute('textLength');
  if (title.getComputedTextLength()>320) { title.setAttribute('textLength','320'); title.setAttribute('lengthAdjust','spacingAndGlyphs'); }
  el('heroStatus').textContent = status;
  const left=216-(el('heroStatus').getComputedTextLength()+16)/2;
  el('healthDot').setAttribute('cx',left+4);
  el('heroStatus').setAttribute('x',left+16);
  el('healthDot').setAttribute('fill',connection==='online'?'#37ab73':connection==='error'?'#e35454':'#83969d');
  el('assistantHeading').textContent = document.title = name;
  el('hero').setAttribute('aria-label',name+' · '+status);
}

function editName(required) {
  if(el('nameDialog').open)return;
  needsName=required;
  previousName=assistantName;
  el('nameTitle').textContent=required?'给助手起个名字':'修改助手名字';
  el('nameInput').value=assistantName;
  el('nameError').hidden=true;
  el('cancelName').hidden=required;
  el('nameDialog').showModal();
  el('nameInput').select();
}
el('rename').onclick=()=>editName(false);
el('cancelName').onclick=()=>el('nameDialog').close();
el('nameDialog').oncancel=e=>{if(needsName)e.preventDefault()};
el('nameDialog').onkeydown=e=>e.stopPropagation();
el('nameForm').onsubmit=async e=>{
  e.preventDefault();
  const save=el('saveName');
  if(save.disabled)return;
  save.disabled=true;
  try {
    const result=await api('settings/assistant-name',{session:chats[active].sid,epoch:currentEpoch,
      previous:previousName,value:el('nameInput').value.trim()});
    assistantName=result.name;
    el('nameDialog').close();
    updateHero();
    await syncChat(chats[active]);
  } catch(error) {
    el('nameError').textContent=error.message;
    el('nameError').hidden=false;
  } finally {save.disabled=false}
};

async function api(path, body) {
  const options = {cache: 'no-store'};
  if (body !== undefined) {
    Object.assign(options, {method: 'POST', headers: {'Content-Type':'application/json','X-Wot-Client':'desktop'},
      body: JSON.stringify(body)});
  }
  const response = await fetch('/api/' + path, options);
  const result = await response.json();
  if (!response.ok) {
    const error = new Error(result.error || '无法连接本地服务。');
    error.status = response.status;
    throw error;
  }
  return result;
}

function emptyChat(sid = crypto.randomUUID(), name = '新对话') {
  return {sid, name, draft:'', messages:[], pending:new Map(), aliases:new Map(), closings:new Map(),
    streams:new Map(), sequence:0, writes:Promise.resolve(), fingerprint:null, retry:null};
}

function withLive(chat) {
  const result=[];
  for(const m of chat.messages){
    const frame=chat.streams?.get(m.request)?.frame;
    result.push(m.followup&&frame?{...m,followup:{...m.followup,live:true,available:!frame.waiting&&(frame.available||frame.checking),waiting:frame.waiting,
      direct:frame.direct,summary:frame.summary}}:m);
    if((!frame?.text&&!frame?.summary) || m.confirmed || chat.messages.some(b=>b.request===m.request&&(b.after||b.confirmed)))continue;
    const preview=chat.messages.find(b=>b.id==='p:'+m.request);
    const anchor=preview || chat.messages.find(b=>b.request===m.request&&b.me);
    if(preview&&!frame.text)continue;
    if(anchor===m)result.push({id:'stream:'+m.request,request:m.request,streaming:true,
      streamSummary:preview?'':frame.summary,s:frame.text,replyTo:m.id,me:false,t:''});
  }
  return result;
}

function watchReply(chat,rid) {
  if(chat.streams.has(rid) || currentEpoch===null)return;
  const epoch=currentEpoch,params=new URLSearchParams({session:chat.sid,request_id:rid,epoch});
  const source=new EventSource('/api/answer-stream?'+params);
  const entry={source,frame:null};
  chat.streams.set(rid,entry);
  source.onmessage=event=>{
    if(currentEpoch!==epoch || !chats.includes(chat)){source.close();return}
    entry.frame=JSON.parse(event.data);
    if(chat===chats[active])paintHistory();
    if(entry.frame.done){source.close();syncChat(chat)}
  };
}

async function directAnswer(rid) {
  const target={session:chats[active].sid,request_id:rid,epoch:currentEpoch};
  try{await api('direct-answer',target);}
  catch(error){toast(error.message)}
}

function paintHistory() {
  const scroll = el('scroll');
  const follow = scroll.scrollTop + scroll.clientHeight >= scroll.scrollHeight - 32;
  const activeElement = el('history').contains(document.activeElement) ? document.activeElement : null;
  const focus = activeElement?.closest('[data-do]')?.dataset.do;
  const link = activeElement?.closest('.wot-markdown a');
  const linkIndex = link ? [...link.closest('.wot-markdown').querySelectorAll('a')].indexOf(link) : -1;
  renderHistory();
  if (focus) {
    const body = el('history').querySelector('foreignObject[data-do="'+CSS.escape(focus)+'"]');
    const target = body?.querySelectorAll('a')[linkIndex] || el('history').querySelector('[data-do="'+CSS.escape(focus)+'"]')
      || el('history').querySelector('[data-do="'+CSS.escape(focus.replace('progress:', 'reply:'))+'"]');
    target?.focus({preventScroll:true});
  }
  if (follow) toBottom();
}

function resetPrivateView(epoch) {
  if(el('proofDialog').open)el('proofDialog').close();
  privacyGeneration++;
  currentEpoch = epoch;
  quoted = expanded = null;
  clearSettings();
  for (const chat of chats) {
    chat.sequence++;
    chat.before=chat.since=null;
    chat.messages = [];
    for(const entry of chat.streams.values())entry.source.close();
    chat.streams.clear();
    chat.draft = '';
    chat.name = '新对话';
    chat.retry = chat.fingerprint = null;
    chat.pending.clear();
    chat.aliases.clear();
    chat.closings.clear();
  }
  el('draft').value = '';
  el('quoteText').textContent = '';
  el('chatList').replaceChildren();
  el('toast').hidden = true;
  if (!el('backdrop').hidden) closeDrawer();
  refresh();
}

function saveEmptyChat(chat){
  if(chat.creating || chat.persisted)return;
  chat.creating=true;
  chat.writes=api('settings/create-session',{session:chat.sid,epoch:currentEpoch})
    .then(()=>syncChat(chat)).catch(error=>toast(error.message)).finally(()=>{chat.creating=false});
}

function newChatAtTop(){
  const fresh=emptyChat();
  chats.unshift(fresh);active=0;
  quoted=expanded=null;el('draft').value='';
  refresh();toBottom();
  saveEmptyChat(fresh);
}

function discardChat(chat){
  if(!chats.includes(chat))return;
  for(const entry of chat.streams.values())entry.source.close();
  chat.streams.clear();
  const selected=chats[active];
  chat.sequence++;
  chats.splice(chats.indexOf(chat),1);
  if(selected===chat){
    clearSettings();
    if(el('proofDialog').open)el('proofDialog').close();
    if(!el('backdrop').hidden)closeDrawer();
    newChatAtTop();
  }else active=chats.indexOf(selected);
  if(!el('backdrop').hidden)renderChatList();
}

function acceptState(chat, state) {
  if(!chats.includes(chat))return;
  if (currentEpoch !== state.epoch) {
    if (currentEpoch !== null && Number(state.epoch) < Number(currentEpoch)) return;
    if (currentEpoch !== null) resetPrivateView(state.epoch);
    currentEpoch = state.epoch;
  }
  connection='online';
  chat.busy=state.busy;
  assistantName=state.assistant_name || '';
  updateHero();
  if (!assistantName && !state.sessions.length && !state.messages.length) editName(true);
  else if (assistantName && needsName && el('nameDialog').open) el('nameDialog').close();
  const selected=chats[active];
  const menuState=()=>JSON.stringify(chats.map(c=>[c.sid,c.name]));
  const menuBefore=el('backdrop').hidden?null:menuState();
  for (const row of state.sessions) {
    const found = chats.find(item => item.sid === row.sid);
    if (found) {found.name = row.name;found.persisted=true}
    else chats.push(Object.assign(emptyChat(row.sid, row.name),{persisted:true}));
  }
  // Keep optimistic creations/sends in place until the server knows about them.
  const order=new Map(state.sessions.map((row,i)=>[row.sid,i]));
  const rank=c=>c.pending.size || !order.has(c.sid)?-1:order.get(c.sid);
  chats.sort((a,b)=>rank(a)-rank(b));
  active=chats.indexOf(selected);
  const visible=new Set(state.sessions.map(row=>row.sid));
  for(const item of [...chats])if(item.persisted && !visible.has(item.sid))discardChat(item);
  if(!chats.includes(chat))return;
  if(menuBefore!==null && !el('backdrop').hidden && menuBefore!==menuState())renderChatList();
  chat.before=state.before;
  if(chat===chats[active])el('older').hidden=!chat.before;
  const rows = state.messages;
  const activeStreams=new Set(rows.filter(m=>m.streaming_request).map(m=>m.request));
  for(const rid of activeStreams)watchReply(chat,rid);
  const streamedFinals=new Set();
  for(const [rid,entry] of chat.streams){
    if(!activeStreams.has(rid)){
      if(entry.frame?.text)streamedFinals.add(rid);
      entry.source.close();chat.streams.delete(rid);
    }
  }
  for (const item of rows) {
    if (item.me && item.request) {
      if (chat.pending.has(item.request)) chat.aliases.set('local:'+item.request, item.id);
      chat.pending.delete(item.request);
      if (chat.retry?.id === item.request) {
        const retry = chat.retry;
        if (chat === chats[active] && el('draft').value === retry.s && quoted?.id === retry.quote?.id) {
          el('draft').value = '';
          quoted = null;
          el('quoteBar').hidden = true;
        } else if (chat !== chats[active] && chat.draft === retry.s) chat.draft = '';
        chat.retry = null;
      }
    }
  }
  const fingerprint = JSON.stringify([rows, Array.from(chat.pending.keys())]);
  if (chat.fingerprint === fingerprint) return;
  chat.fingerprint = fingerprint;

  // Only the drawer's 260 ms closing transition is timed locally.
  // A real final message is required before this transition can start.
  const previous = new Map(chat.messages.map(m => [m.id, m]));
  for (const final of rows) {
    if (!final.after || streamedFinals.has(final.request)) continue;
    const progress = previous.get(final.after)?.followup;
    if (progress && !chat.closings.has(final.after)) {
      chat.closings.set(final.after, {start:performance.now(), progress, final});
    }
  }
  const hiddenFinals = new Set();
  for (const m of rows) {
    const closing = chat.closings.get(m.id);
    if (closing) {
      m.followup = {...closing.progress, memory:100, compose:100, eta:0, index:closing.progress.total};
      hiddenFinals.add(closing.final.id);
    }
  }
  chat.messages = rows.filter(m => !hiddenFinals.has(m.id)).concat([...chat.pending.values()]);
  if (chat === chats[active]) paintHistory();
  if (chat.closings.size && !animation) animation = requestAnimationFrame(animateClosing);
}

function animateClosing(now) {
  animation = 0;
  let remaining = false;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  for (const chat of chats) {
    if (!chat.closings.size) continue;
    for (const [id, closing] of chat.closings) {
      const pos = chat.messages.findIndex(m => m.id === id);
      const first = chat.messages[pos];
      const open = reduced ? 0 : Math.max(0, 1 - (now-closing.start)/260);
      if (!first || !open) {
        chat.closings.delete(id);
        if (first) {
          delete first.followup;
          chat.messages.splice(pos+1, 0, closing.final);
        }
        if (expanded === id) expanded = null;
      } else {
        first.followup.open = open;
        remaining = true;
      }
    }
    if (chat === chats[active]) paintHistory();
  }
  if (remaining) animation = requestAnimationFrame(animateClosing);
}

async function syncChat(chat) {
  const seq = ++chat.sequence, generation = privacyGeneration;
  try {
    const result = await api('state?session='+encodeURIComponent(chat.sid)+(chat.since?'&since='+chat.since:''));
    if (generation === privacyGeneration && seq === chat.sequence) acceptState(chat, result);
  } catch (error) {
    if(seq!==chat.sequence || generation!==privacyGeneration || chat!==chats[active])return;
    connection=error.status>=500?'error':'offline';
    updateHero();
    if (chat === chats[active] && !chat.offline) toast(error.message);
    chat.offline = true;
    return;
  }
  chat.offline = false;
}

el('older').onclick=async()=>{
  const chat=chats[active],generation=privacyGeneration,button=el('older'),scroll=el('scroll');
  if(!chat.before || button.disabled)return;
  button.disabled=true;
  try{
    const page=await api('state?session='+encodeURIComponent(chat.sid)+'&before='+chat.before);
    if(chat!==chats[active] || generation!==privacyGeneration || page.epoch!==currentEpoch)return;
    if(!page.messages.length){chat.before=null;button.hidden=true;return}
    const top=scroll.scrollTop,height=scroll.scrollHeight;
    chat.since=page.messages[0].turn;
    await syncChat(chat);
    if(chat===chats[active] && generation===privacyGeneration)scroll.scrollTop=top+scroll.scrollHeight-height;
  }catch(error){toast(error.message)}finally{button.disabled=false}
};

function send() {
  const s = el('draft').value.trim();
  if (!s || !booted) { el('draft').focus(); return; }
  if (Array.from(s).length > 6000) { toast('每条消息最多 6000 字。'); return; }
  const chat = chats[active], quote = quoted && {...quoted}, epoch = currentEpoch;
  const retry = chat.retry;
  const id = retry && retry.s === s && retry.quote?.id === quote?.id ? retry.id : crypto.randomUUID();
  const request = {id, s, quote};
  let options;
  try { options = getRetrievalOptions(); }
  catch (error) { toast(error.message); return; }
  const bubble = {id:'local:'+id, request:id, me:true, s, quote, pending:true,
    t:new Date().toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'})};
  if (!chat.messages.length) chat.name = Array.from(s).slice(0,13).join('');
  chats.splice(active,1);chats.unshift(chat);active=0;
  chat.pending.set(id, bubble);
  chat.messages.push(bubble);
  quoted = null;
  chat.draft = el('draft').value = '';
  refresh(); toBottom();
  // Order the small reservation requests. Model work continues independently in backend workers.
  chat.writes = chat.writes.then(async () => {
    if (currentEpoch !== epoch) return;
    const ref = quote && (chat.aliases.get(quote.id) || quote.id);
    try {
      const result = await api('turn', {session:chat.sid, epoch, text:s, request_id:id, quote_ref:ref, options});
      if (currentEpoch !== epoch) return;
      watchReply(chat,id);
      chat.aliases.set(bubble.id, result.user_ref);
      await syncChat(chat);
    } catch (error) {
      if (currentEpoch !== epoch) return;
      chat.pending.delete(id);
      chat.messages = chat.messages.filter(m => m.id !== bubble.id);
      chat.fingerprint = null;
      chat.retry = request;
      if (chat === chats[active]) {
        if (!el('draft').value && !quoted) {
          el('draft').value = s;
          quoted = quote;
        }
        refresh(); toast(error.message);
      } else if (!chat.draft) chat.draft = s;
      await syncChat(chat);
    }
  });
}

window.addEventListener('drawer-privacy-change', event => {
  resetPrivateView(event.detail.epoch);
  syncChat(chats[active]);
});

async function start() {
  const initial = chats[0];
  try {
    const state = await api('state');
    if (state.session) initial.sid = state.session;
    acceptState(initial, state);
    booted = true;
    el('draft').disabled = false;
    refresh(); toBottom();
    async function poll() {
      await syncChat(chats[active]);
      setTimeout(poll, document.hidden ? 2000 : 650);
    }
    setTimeout(poll, 650);
  } catch (error) {
    toast(error.message);
    connection=error.status>=500?'error':'offline';
    updateHero();
    setTimeout(start, 1500);
  }
}

chats.push(emptyChat());
mountSettings();
addEventListener('resize',resize);
resize(); refresh();
el('draft').disabled = true;
start();
