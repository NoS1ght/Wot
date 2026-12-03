/* Local markdown-it 15.0.3, shared by live replies and restored history. */
const bubbleMarkdown = (() => {
  const parser = markdownit({html:false, breaks:true, linkify:false});
  parser.inline.ruler.after('link', 'memory_citation', (state, silent) => {
    if (state.linkLevel || state.src[state.pos] !== '[') return false;
    const match = /^\[([MS]\d+(?:@v\d+)?)[ \t]*\]/.exec(state.src.slice(state.pos, state.posMax));
    if (!match) return false;
    if (!silent) state.push('memory_citation', 'sup', 0).content = match[1];
    state.pos += match[0].length;
    return true;
  });
  parser.renderer.rules.memory_citation = (tokens, index) =>
    '<sup class="memory-citation"><button type="button" data-citation="'+tokens[index].content+
    '" aria-label="查看 '+tokens[index].content+' 原文">'+tokens[index].content+'</button></sup>';
  const normalLink = parser.validateLink;
  parser.validateLink = href => /^https?:\/\//i.test(href) && normalLink(href);
  parser.renderer.rules.link_open = (tokens, index, options, env, renderer) => {
    tokens[index].attrSet('target', '_blank');
    tokens[index].attrSet('rel', 'noopener noreferrer');
    return renderer.renderToken(tokens, index, options);
  };
  parser.renderer.rules.image = (tokens, index) => parser.utils.escapeHtml(
    parser.renderer.renderInlineAsText(tokens[index].children || [], parser.options, {}));

  const probe = document.createElement('div');
  probe.className = 'wot-markdown md-measure';
  probe.setAttribute('aria-hidden','true');
  document.body.append(probe);

  // Retain measurements only for messages still displayed. Progress animation redraws the SVG.
  let layouts = new Map();
  function measure(message, minWidth) {
    const old = layouts.get(message.id);
    if (old && old.source === message.s && old.minWidth === minWidth) return old;
    const html = parser.render(message.s);
    probe.style.minWidth = minWidth + 'px';
    probe.innerHTML = html;
    const box = probe.getBoundingClientRect();
    // Edge rounds the scaled SVG viewport and the HTML line boxes independently.
    const layout = {source:message.s, minWidth, html, width:Math.ceil(box.width),
      height:Math.max(25,Math.ceil(box.height)) + 3, text:probe.innerText.trim()};
    probe.replaceChildren();
    return layout;
  }
  function prepare(messages) {
    const current = new Map();
    for (const m of messages) {
      if (!m.me) current.set(m.id, measure(m, (m.quote ? 256 : m.replyTo ? 192 : 58) - 34));
    }
    layouts = current;
  }
  function excerpt(quote) {
    const layout = layouts.get(quote.id);
    if (layout && (layout.source === quote.s || layout.text === quote.s)) return layout.text.replace(/\s+/g, ' ');
    return quote.s;
  }
  return {prepare, get:id => layouts.get(id), excerpt};
})();
