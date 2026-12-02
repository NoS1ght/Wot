/* The HTML owns layout and interaction. This adapter supplies its message objects. */
let currentEpoch = null;
let booted = false;
let privacyGeneration = 0;
let animation = 0;
let assistantName = '', connection = 'connecting', previousName = '', needsName = false;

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
    sequence:0, writes:Promise.resolve(), fingerprint:null, retry:null};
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
  privacyGeneration++;
  currentEpoch = epoch;
  quoted = expanded = null;
  clearSettings();
  for (const chat of chats) {
    chat.sequence++;
    chat.messages = [];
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

function acceptState(chat, state) {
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
  for (const row of state.sessions) {
    const found = chats.find(item => item.sid === row.sid);
    if (found) found.name = row.name;
    else chats.push(emptyChat(row.sid, row.name));
  }
  const rows = state.messages;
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
    if (!final.after) continue;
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
    const result = await api('state?session='+encodeURIComponent(chat.sid));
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
