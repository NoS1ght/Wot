/* The drawer and chat share the desktop HTTP client and privacy epoch. */
(() => {
  'use strict';
  let session = null, epoch = null, generation = 0;
  const panels = new Map();
  const el = id => document.getElementById(id);
  const node = (tag, content) => {
    const element = document.createElement(tag);
    if (content != null) element.textContent = String(content);
    return element;
  };
  function button(label, action) {
    const b = node('button', label);
    b.type = 'button';
    b.className = 'small';
    b.addEventListener('click', async () => {
      b.disabled = true;
      try { await action(); } finally { b.disabled = false; }
    });
    return b;
  }
  function row(label, control) {
    const line = node('label');
    line.className = 'row';
    line.append(node('span', label), control);
    return line;
  }
  function choiceRow(label, id, options, initial) {
    const line=node('div'), picker=node('div'), trigger=node('button'), menu=node('div');
    line.className='row'; picker.className='choice-picker'; menu.className='choice-menu';
    trigger.type='button';trigger.id=id;trigger.className='choice-trigger';
    menu.id=id+'Options';menu.hidden=true;menu.setAttribute('role','menu');menu.setAttribute('aria-label',label);
    trigger.setAttribute('aria-haspopup','menu');trigger.setAttribute('aria-controls',menu.id);
    trigger.setAttribute('aria-expanded','false');
    function choose(option){
      trigger.value=option.value;trigger.textContent=option.textContent;
      trigger.setAttribute('aria-label',label+'：'+option.textContent);
      for(const entry of menu.children)entry.setAttribute('aria-checked',String(entry===option));
    }
    function close(){
      menu.hidden=true;trigger.setAttribute('aria-expanded','false');
    }
    function open(){
      menu.hidden=false;trigger.setAttribute('aria-expanded','true');
      const drawer=el('drawer').getBoundingClientRect(), bounds=trigger.getBoundingClientRect();
      menu.classList.toggle('above',drawer.bottom-bounds.bottom<menu.getBoundingClientRect().height && bounds.top-drawer.top>drawer.bottom-bounds.bottom);
      menu.querySelector('[aria-checked=true]').focus({preventScroll:true});
      menu.querySelector('[aria-checked=true]').scrollIntoView({block:'nearest'});
    }
    for(const [key,text] of options){
      const option=node('button',text);option.type='button';option.value=String(key);
      option.setAttribute('role','menuitemradio');option.tabIndex=-1;
      option.onclick=()=>{choose(option);close();trigger.focus();trigger.dispatchEvent(new Event('change',{bubbles:true}))};
      menu.append(option);
    }
    choose([...menu.children].find(o=>o.value===initial)||menu.firstElementChild);
    trigger.onclick=()=>menu.hidden?open():close();
    trigger.onkeydown=e=>{if(['ArrowDown','ArrowUp'].includes(e.key)){e.preventDefault();open()}};
    menu.onkeydown=e=>{
      if(e.key==='Escape'){e.preventDefault();e.stopPropagation();close();trigger.focus();return}
      const buttons=[...menu.children],i=buttons.indexOf(document.activeElement);
      const next={Home:0,End:buttons.length-1,ArrowDown:(i+1)%buttons.length,ArrowUp:(i+buttons.length-1)%buttons.length}[e.key];
      if(next!==undefined){e.preventDefault();buttons[next].focus()}
    };
    picker.onfocusout=e=>{if(!picker.contains(e.relatedTarget))close()};
    picker.append(trigger,menu);line.append(node('span',label),picker);
    return line;
  }
  function input(id, type) {
    const control = node('input');
    control.type = type;
    control.id = id;
    return control;
  }
  function details(title) {
    const box = node('details');
    box.append(node('summary', title));
    return box;
  }
  function retrieval() {
    const box = details('模型与检索');
    const hybrid = input('bsHybrid', 'checkbox');
    hybrid.checked = true;
    const saved = storage.read('retrieval', {}) || {};
    const method = choiceRow('向量检索方案','bsMethod', [['qwen','Qwen3 单向量'], ['original','BM25 + BGE']],saved.original_retrieval?'original':'qwen');
    const methodButton=method.querySelector('.choice-trigger');
    hybrid.onchange = () => { methodButton.disabled = !hybrid.checked; };
    const evidence = choiceRow('回答使用的证据','bsEvidence', [
      ['', '按服务配置'], ['llm', '分批筛选'], ['joint', '分批筛选＋跨批复核'],
      ['source', '按原文核验证据'], ['fast', '快速筛选'], ['all', '全部候选']
    ],saved.evidence_filter_mode||'');
    const judge = choiceRow('证据相关性判断','bsJudge',[
      ['', '按服务配置'], ['cloud','原 API'], ['local','本地 Qwen3.5-9B · Q4']
    ],saved.relevance_provider||'');
    const start = input('bsStart', 'date'), end = input('bsEnd', 'date');
    start.onchange = () => { end.min = start.value; };
    end.onchange = () => { start.max = end.value; };
    box.append(row('使用向量检索', hybrid), method,
      evidence, judge, row('事件开始日期', start), row('事件结束日期', end),
      node('p', '日期可留空。长期事实仍可参与检索。'));
    hybrid.checked = saved.hybrid !== false;
    methodButton.disabled = !hybrid.checked;
    start.value = saved.start || '';
    end.value = saved.end || '';
    start.max = end.value; end.min = start.value;
    box.addEventListener('change', () => {
      if (start.validity.valid && end.validity.valid) storage.write('retrieval', getRetrievalOptions());
    });
    return box;
  }
  window.getRetrievalOptions = () => {
    const start = el('bsStart').value || null, end = el('bsEnd').value || null;
    if (start && end && start > end) throw new Error('开始日期不能晚于结束日期。');
    return {hybrid:el('bsHybrid').checked, original_retrieval:el('bsMethod').value === 'original',
      evidence_filter_mode:el('bsEvidence').value || null, relevance_provider:el('bsJudge').value || null, start, end};
  };

  function request(name, payload = {}) {
    return api('settings/' + name, {session, epoch, ...payload});
  }
  function valid(panel, token, serial) {
    return generation === token && panel.serial === serial && panel.box.open;
  }
  function showError(parent, error) {
    const message = node('p', error.message || '读取失败，请重试。');
    message.setAttribute('role', 'alert');
    parent.append(message);
  }
  function clearPanel(panel) {
    panel.serial++;
    panel.body.replaceChildren();
  }
  async function populate(panel, message) {
    clearPanel(panel);
    const token = generation, serial = panel.serial;
    const live = () => valid(panel, token, serial);
    if (!session || !panel.box.open) return;
    panel.body.append(node('p', '正在读取…'));
    try {
      const data = await request(panel.name);
      if (!live()) return;
      panel.body.replaceChildren();
      if (message) {
        const feedback = node('p', message);
        feedback.setAttribute('role', 'status');
        panel.body.append(feedback);
      }
      panel.paint(panel.body, data, {
        live,
        async save(name, payload, feedback) {
          if (!live()) return;
          const before = epoch;
          try {
            const result = await request(name, payload);
            if (result.epoch !== before && result.epoch >= currentEpoch) {
              const sid = session;
              window.clearSettings();
              window.dispatchEvent(new CustomEvent('drawer-privacy-change', {detail:{epoch:result.epoch}}));
              if (sid && !el('backdrop').hidden) window.loadSettings(sid, result.epoch);
            } else if (live()) await populate(panel, feedback);
          } catch (error) { if (live()) showError(panel.body, error); }
        }
      });
    } catch (error) {
      if (live()) {
        panel.body.replaceChildren();
        showError(panel.body, error);
        panel.body.append(button('重新读取', () => populate(panel)));
      }
    }
  }
  function persona(body, data, actions) {
    const editor = node('textarea');
    editor.value = data.persona;
    editor.maxLength = 2400;
    editor.setAttribute('aria-label','长期系统提示词');
    body.append(editor, button('保存提示词', () => actions.save('save-personality',
      {value:editor.value}, '已保存，从下一轮生效。')), node('h3','从交流中学到的偏好'));
    if (!data.learned.length) body.append(node('p','尚无已记录的交流偏好。'));
    for (const item of data.learned) body.append(node('p', item.summary + ' · M' + item.id));
  }
  function tasks(body, data, actions) {
    if (!data.tasks.length) body.append(node('p','暂无待办提醒。'));
    else body.append(node('p','按北京时间排列'));
    for (const task of data.tasks) {
      const line = node('div');
      line.className = 'row';
      line.append(node('span', task.description), button('取消提醒', () =>
        actions.save('cancel-task', {id:task.id}, '已取消提醒。')));
      body.append(line);
    }
  }
  function memoryCard(item, actions) {
    const prefix = 'M' + item.version.memory_id;
    const card = details(prefix + ' · ' + item.text.slice(0,70));
    card.append(node('p', item.text));
    const statusNames = {cancelled:'已取消',written:'已写完',completed:'已完成',submitted:'已提交'};
    const kind = item.kind === 'semantic' ? '语义记忆' : item.state === 'plan' ? '计划' : '事件';
    card.append(node('p', [kind, '版本 ' + item.version.version, statusNames[item.agenda_status]].filter(Boolean).join(' · ')));
    if (item.event_start || item.event_end) card.append(node('p',
      '事件范围 ' + (item.event_start || '未指定') + ' ～ ' + (item.event_end || '未指定')));
    if (item.expires_at) card.append(node('p', '到期 ' + item.expires_at));
    if (item.related?.length) card.append(node('p', '相关记录 ' + item.related.map(id=>'M'+id).join('、')));
    if (item.derivation_state) {
      const states = {pending:'等待后台提取', running:'正在后台提取', failed:'后台提取失败'};
      card.append(node('p', states[item.derivation_state] || item.derivation_state));
      if (item.derivation_state === 'failed' && item.derivation_available)
        card.append(button('重试后台提取', () => actions.save('retry-derivation',{id:item.id},'已请求重试。')));
    }
    const source = details('记忆原文'), content = node('div');
    source.append(content);
    let revision = 0;
    source.ontoggle = async () => {
      const current = ++revision;
      content.replaceChildren();
      if (!source.open || !actions.live()) return;
      const live = () => actions.live() && current === revision && source.open && card.isConnected;
      content.append(node('p','正在读取…'));
      try {
        const data = await request('source', {id:item.id});
        if (!live()) return;
        content.replaceChildren();
        if (!data.sources.length) content.append(node('p','来源已失效。'));
        for (const s of data.sources) {
          content.append(node('p', '会话 ' + s.session + ' · 消息 #' + s.message_id + ' · ' + s.created_at),
            node('blockquote', s.quote));
          if (s.text !== s.quote) content.append(node('p', s.text));
        }
      } catch (error) { if (live()) {content.replaceChildren(); showError(content,error);} }
    };
    const editor = node('textarea');
    editor.value = item.text;
    editor.maxLength = 6000;
    editor.setAttribute('aria-label', '修正 '+prefix);
    const edit = details('修正或忘掉');
    edit.append(editor, button('保存修正', () => actions.save('correct', {id:item.id,value:editor.value}, '已修正。')),
      button('忘掉这条记忆', () => {
        if (confirm('忘掉 '+prefix+'？重叠原句支持的记忆也会移除，原始整段将隐藏。'))
          return actions.save('forget', {id:item.id}, '已忘掉。');
      }));
    card.append(source, edit);
    return card;
  }
  function memories(body, data, actions) {
    if(data.unfinished?.length){
      const pending=details('本会话未完成的写入（'+data.unfinished.length+'）');
      for(const job of data.unfinished){
        const state=job.state==='compare'?'等待核对原记录':job.state==='review'?'需确认':job.state==='draft'?'待处理':'等待重试';
        pending.append(node('p',state+' · '+job.quotes.join('；')));
      }
      body.append(pending);
    }
    const report = details('空闲整理报告');
    for (const [person, dates] of data.report) {
      report.append(node('p', '与'+person+'有 '+dates.length+' 天的共同活动记录，关系待确认。'),
        node('p', dates.map(([day,id])=> day+' [M'+id+']').join(' · ')));
    }
    if (!data.report.length) report.append(node('p','暂无待确认的关系线索。'));
    const category = choiceRow('显示类别','bsCategory', [['','全部'],['semantic','语义记忆'],['episode','情景记忆']]);
    const filter=category.querySelector('.choice-trigger');
    const list = node('div');
    const draw = () => {
      const selected = data.memories.filter(item => !filter.value || item.kind === filter.value);
      list.replaceChildren(...selected.map(item => memoryCard(item, actions)));
      if (!selected.length) list.append(node('p','暂无此类记忆。'));
    };
    filter.onchange = draw;
    draw();
    body.append(report, category, list);
  }
  function logs(body, data, actions) {
    if (data.latest) {
      const metrics = details('最近一轮性能与上下文');
      metrics.append(node('pre',JSON.stringify(data.latest,null,2)));
      body.append(metrics);
    }
    if (!data.turns.length) {body.append(node('p','本会话暂无可查看的逐轮记录。')); return;}
    const turnRow = choiceRow('本会话日志','bsTurn', [['','选择轮次'], ...data.turns.map(t => [t.id,'#'+t.id+' · '+t.date])]);
    const turn=turnRow.querySelector('.choice-trigger');
    const display = node('div');
    let serial = 0;
    turn.onchange = async () => {
      const token = ++serial;
      const live = () => token === serial && actions.live();
      display.replaceChildren();
      if (!turn.value) return;
      try {
        const data = await request('trace', {id:Number(turn.value)});
        if (live()) display.append(data.trace ? node('pre',JSON.stringify(data.trace,null,2)) : node('p','这轮记录已失效。'));
      } catch (error) {if (live()) showError(display,error);}
    };
    body.append(turnRow, display);
  }
  window.mountSettings = () => {
    if (el('bsHybrid')) return;
    const root = el('businessSettings');
    const css = node('style', `
      #businessSettings {margin-top:18px}
      #businessSettings details {margin:8px 0;background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:9px 12px}
      #businessSettings details details {border-radius:9px;padding:7px 9px}
      #businessSettings summary {cursor:pointer;font-size:16px;overflow-wrap:anywhere;padding:4px 0}
      #businessSettings textarea {position:static;display:block;width:100%;height:90px;margin:8px 0;padding:8px;resize:vertical;background:var(--ghost);color:var(--ink);border:1px solid var(--line);border-radius:8px}
      #businessSettings pre,#businessSettings blockquote {white-space:pre-wrap;overflow-wrap:anywhere;font-size:16px;margin:8px 0}
      #businessSettings h3 {font-size:16px} #businessSettings p {white-space:pre-wrap;overflow-wrap:anywhere;font-size:16px;color:var(--ink)}
      #businessSettings button {margin:3px} #businessSettings [role=alert] {color:var(--ink)}
      #businessSettings input[type=date] {max-width:155px;color:var(--ink);background:var(--ghost);border:1px solid var(--line);border-radius:6px}
    `);
    root.append(css, retrieval());
    for (const [name,label,paint] of [['personality','性格与交流偏好',persona],['tasks','已安排事务',tasks],
      ['memories','记忆与来源',memories],['logs','性能与逐轮日志',logs]]) {
      const box = details(label), body = node('div');
      const panel = {name,box,body,paint,serial:0};
      box.append(body);
      box.ontoggle = () => {if (box.open) populate(panel); else clearPanel(panel);};
      panels.set(name, panel);
      root.append(box);
    }
  };
  window.clearSettings = () => {
    generation++;
    session = epoch = null;
    for (const panel of panels.values()) {clearPanel(panel); panel.box.open = false;}
  };
  window.loadSettings = (sid, privacyEpoch = currentEpoch) => {
    generation++;
    session = sid;
    epoch = privacyEpoch;
    for (const panel of panels.values()) {
      if (panel.box.open) populate(panel);
      else clearPanel(panel);
    }
  };
})();
