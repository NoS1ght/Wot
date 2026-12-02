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
  function select(id, options) {
    const control = node('select');
    control.id = id;
    for (const [key, label] of options) control.add(new Option(label, key));
    return control;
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
    const method = select('bsMethod', [['qwen','Qwen3 单向量'], ['original','BM25 + BGE']]);
    hybrid.onchange = () => { method.disabled = !hybrid.checked; };
    const evidence = select('bsEvidence', [
      ['', '按服务配置'], ['llm', '分批筛选'], ['joint', '分批筛选＋跨批复核'],
      ['source', '按原文核验证据'], ['fast', '快速筛选'], ['all', '全部候选']
    ]);
    const start = input('bsStart', 'date'), end = input('bsEnd', 'date');
    start.onchange = () => { end.min = start.value; };
    end.onchange = () => { start.max = end.value; };
    box.append(row('使用向量检索', hybrid), row('向量检索方案', method),
      row('回答使用的证据', evidence), row('事件开始日期', start), row('事件结束日期', end),
      node('p', '日期可留空。长期事实仍可参与检索。'));
    const saved = storage.read('retrieval', {}) || {};
    hybrid.checked = saved.hybrid !== false;
    method.value = saved.original_retrieval ? 'original' : 'qwen';
    method.disabled = !hybrid.checked;
    if ([...evidence.options].some(o => o.value === saved.evidence_filter_mode)) {
      evidence.value = saved.evidence_filter_mode;
    }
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
      evidence_filter_mode:el('bsEvidence').value || null, start, end};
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
    const report = details('空闲整理报告');
    for (const [person, dates] of data.report) {
      report.append(node('p', '与'+person+'有 '+dates.length+' 天的共同活动记录，关系待确认。'),
        node('p', dates.map(([day,id])=> day+' [M'+id+']').join(' · ')));
    }
    if (!data.report.length) report.append(node('p','暂无待确认的关系线索。'));
    const filter = select('bsCategory', [['','全部'],['semantic','语义记忆'],['episode','情景记忆']]);
    const list = node('div');
    const draw = () => {
      const selected = data.memories.filter(item => !filter.value || item.kind === filter.value);
      list.replaceChildren(...selected.map(item => memoryCard(item, actions)));
      if (!selected.length) list.append(node('p','暂无此类记忆。'));
    };
    filter.onchange = draw;
    draw();
    body.append(report, row('显示类别', filter), list);
  }
  function logs(body, data, actions) {
    if (data.latest) {
      const metrics = details('最近一轮性能与上下文');
      metrics.append(node('pre',JSON.stringify(data.latest,null,2)));
      body.append(metrics);
    }
    if (!data.turns.length) {body.append(node('p','本会话暂无可查看的逐轮记录。')); return;}
    const turn = select('bsTurn', [['','选择轮次'], ...data.turns.map(t => [t.id,'#'+t.id+' · '+t.date])]);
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
    body.append(row('本会话日志', turn), display);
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
