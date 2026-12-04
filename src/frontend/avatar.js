/* The portrait canvas lives outside the SVG that Wot refreshes when chat state changes. */
const avatarMenu = (() => {
  const menu = el('avatarMenu');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const saved = storage.read('planet', {}) || {};
  const number = (value, min, max, fallback) =>
    Number.isFinite(value) && value >= min && value <= max ? value : fallback;
  const settings = {
    color: /^#[0-9a-f]{6}$/i.test(saved.color) ? saved.color : '#367bcd',
    speed: number(saved.speed, .2, 2, 1),
    flow: number(saved.flow, 0, 100, 55),
    shadow: number(saved.shadow, 0, 100, 12),
    paused: typeof saved.paused === 'boolean' ? saved.paused : motion.matches
  };
  let photo = storage.read('avatar', '');
  if (typeof photo !== 'string' || !/^data:image\/(png|jpeg|webp);base64,/i.test(photo)) photo = '';
  let planet = !photo || storage.read('avatarMode', 'photo') === 'planet';
  const legacy = {...saved};
  if (photo) Object.assign(legacy,{photo,mode:planet?'planet':'photo'});
  let pending = storage.read('avatarPending', {}) || {};
  let ready = false, writing = false, retryTimer, warned = false;
  let manualPlayback = typeof saved.paused === 'boolean';

  // Keep edits locally until the shared desktop database acknowledges them.
  function persist(changes) {
    Object.assign(pending,changes);
    storage.write('avatarPending',pending);
    clearTimeout(retryTimer);
    retryTimer=setTimeout(flush,120);
  }
  async function postAvatar(data) {
    const response=await fetch('/api/avatar',{method:'POST',headers:{
      'Content-Type':'application/json','X-Wot-Client':'desktop'},body:JSON.stringify(data)});
    if (!response.ok) throw Error('save');
  }
  async function flush() {
    if (!ready || writing || !Object.keys(pending).length) return;
    writing=true;
    const changes={...pending};
    try {
      await postAvatar({changes});
      for (const key of Object.keys(changes)) {
        if (pending[key]===changes[key]) delete pending[key];
      }
      storage.write('avatarPending',pending);
      warned=false;
    } catch {
      if (!warned) toast('头像设置暂未保存，将自动重试');
      warned=true;
    } finally {
      writing=false;
      if (Object.keys(pending).length) {
        clearTimeout(retryTimer);
        retryTimer=setTimeout(flush,warned?3000:0);
      }
    }
  }
  async function restore() {
    try {
      const response=await fetch('/api/avatar',{cache:'no-store'});
      if (!response.ok) throw Error('read');
      const stored=await response.json();
      if (!Object.keys(stored).length && Object.keys(legacy).length) {
        const initial={};
        for (const key of Object.keys(settings)) if(key in legacy) initial[key]=settings[key];
        if (legacy.photo) Object.assign(initial,{photo:legacy.photo,mode:legacy.mode});
        await postAvatar({initial});
      }
      const value={...stored,...pending};
      for (const key of Object.keys(settings)) if(key in value) settings[key]=value[key];
      if ('paused' in value) manualPlayback=true;
      if ('photo' in value) photo=value.photo;
      if (value.mode) planet=value.mode==='planet' || !photo;
      if (photo) el('photoFace').src=photo;
      palette=PlanetRender.makePalette(settings.color);
      updateControls(); showMode(); paint();
      ready=true;
      flush();
    } catch {
      if (!warned) toast('桌面头像设置暂不可用，将自动重试');
      warned=true;
      setTimeout(restore,3000);
    }
  }
  let renderer, loading = false, frameId = 0, last = 0, clock = 0, lost = false;
  let selection = 0;
  let drawnDensity = 0;
  let palette = PlanetRender.makePalette(settings.color);
  if (photo) el('photoFace').src = photo;

  function paint() {
    if (!planet || !renderer || lost) return;
    renderer.draw(clock, settings.flow / 55, palette, settings.shadow / 100);
  }
  function fitCanvas() {
    if (!planet || !renderer || lost) return;
    const {canvas} = renderer;
    // The chat stage is scaled by a CSS transform. clientWidth omits that scale.
    const width = canvas.getBoundingClientRect().width;
    if (!width) return;
    drawnDensity = window.devicePixelRatio;
    const pixels = Math.max(1, Math.round(width * drawnDensity * (window.visualViewport?.scale || 1)));
    if (canvas.width !== pixels) canvas.width = canvas.height = pixels;
    paint();
  }
  let fitFrame = 0;
  function scheduleFit() {
    if (fitFrame) return;
    fitFrame = requestAnimationFrame(() => { fitFrame = 0; fitCanvas(); });
  }
  function watchPixelDensity() {
    matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`).addEventListener('change', () => {
      watchPixelDensity();
      scheduleFit();
    }, {once:true});
  }
  function frame(now) {
    if (!last) last = now;
    const dt = now - last;
    if (dt >= 1000 / (renderer.hardware ? 30 : 16) - .6) {
      last = now;
      clock += Math.min(dt, 130) * settings.speed / 1000;
      paint();
    }
    frameId = requestAnimationFrame(frame);
  }
  function playback() {
    cancelAnimationFrame(frameId);
    last = 0;
    if (planet && renderer && !lost && !settings.paused && !document.hidden) {
      frameId = requestAnimationFrame(frame);
    }
  }
  async function loadRenderer() {
    if (loading || renderer || !planet) return;
    loading = true;
    try {
      renderer = await PlanetRender.create(el('planetFace'));
      fitCanvas();
      playback();
    } catch {
      toast('星球头像未能载入，请重新选择动态星球。');
    } finally { loading = false; }
  }
  function showMode() {
    el('photoFace').hidden = planet;
    el('planetFace').hidden = !planet;
    el('planetControls').hidden = !planet;
    el('usePlanet').setAttribute('aria-pressed', String(planet));
    el('usePhoto').setAttribute('aria-pressed', String(!planet));
    playback();
    if (planet) { fitCanvas(); loadRenderer(); }
  }
  function choosePlanet(value, changes={}) {
    selection++;
    planet = value;
    storage.write('avatarMode', planet ? 'planet' : 'photo');
    persist({...changes,mode:planet?'planet':'photo'});
    flush();
    showMode();
  }
  function updateControls() {
    el('cloudColor').value = settings.color;
    el('cloudHex').value = settings.color.toUpperCase();
    el('planetSpeed').value = settings.speed;
    el('planetFlow').value = settings.flow;
    el('planetShadow').value = settings.shadow;
    el('speedValue').value = settings.speed.toFixed(1) + '×';
    el('flowValue').value = settings.flow + '%';
    el('shadowValue').value = settings.shadow + '%';
    el('planetPlayback').textContent = settings.paused ? '继续动画' : '暂停动画';
  }
  function save(key) { storage.write('planet', settings); persist({[key]:settings[key]}); }
  function setColor(value) {
    settings.color = value;
    palette = PlanetRender.makePalette(value);
    el('cloudColor').value = value;
    save('color'); paint();
  }
  el('cloudColor').oninput = e => {
    setColor(e.target.value);
    el('cloudHex').value = settings.color.toUpperCase();
  };
  el('cloudHex').oninput = e => {
    const value = e.target.value.trim().replace(/^#/, '');
    if (/^[a-f0-9]{6}$/i.test(value)) setColor('#'+value);
  };
  el('cloudHex').onblur = e => {
    const short = e.target.value.trim().match(/^#?([a-f0-9]{3})$/i);
    if (short) setColor('#' + Array.from(short[1], c => c+c).join(''));
    e.target.value = settings.color.toUpperCase();
  };
  el('cloudHex').onkeydown = e => { if (e.key === 'Enter') e.target.blur(); };
  el('cloudColor').onchange=flush;
  el('cloudHex').onchange=flush;
  for (const [id,key] of [['planetSpeed','speed'],['planetFlow','flow'],['planetShadow','shadow']]) {
    el(id).oninput = e => {
      settings[key] = Number(e.target.value);
      updateControls(); save(key); paint();
    };
    el(id).onchange=flush;
  }
  el('planetPlayback').onclick = () => {
    manualPlayback=true;
    settings.paused = !settings.paused;
    updateControls(); save('paused'); flush(); playback();
  };
  motion.addEventListener('change', e => {
    if (manualPlayback) return;
    settings.paused = e.matches;
    updateControls(); playback();
  });
  el('usePlanet').onclick = () => choosePlanet(true);
  el('usePhoto').onclick = () => photo ? choosePlanet(false) : el('upload').click();
  el('importPhoto').onclick = () => el('upload').click();
  el('upload').onchange = async e => {
    const file = e.target.files[0];
    if (!file) return;
    const attempt = ++selection;
    e.target.value = '';
    const url = URL.createObjectURL(file);
    try {
      const img = new Image();
      img.src = url;
      await img.decode();
      if (attempt !== selection) return;
      const buffer = document.createElement('canvas');
      buffer.width = buffer.height = 256;
      const side = Math.min(img.naturalWidth,img.naturalHeight);
      buffer.getContext('2d').drawImage(img,(img.naturalWidth-side)/2,(img.naturalHeight-side)/2,
        side,side,0,0,256,256);
      photo = buffer.toDataURL('image/png');
      el('photoFace').src = photo;
      storage.write('avatar', photo);
      choosePlanet(false,{photo});
      toast('已选择照片头像');
    } catch { if (attempt === selection) toast('无法读取这张图片'); }
    finally { URL.revokeObjectURL(url); }
  };
  function trigger() { return el('heroArt').querySelector('[data-do="avatar"]'); }
  function close(focus = true) {
    flush();
    menu.hidden = true;
    trigger()?.setAttribute('aria-expanded','false');
    if (focus) trigger()?.focus();
  }
  function open() {
    menu.hidden = false;
    trigger()?.setAttribute('aria-expanded','true');
    el('closeAvatar').focus();
  }
  el('closeAvatar').onclick = () => close();
  document.addEventListener('pointerdown', e => {
    if (!menu.hidden && !menu.contains(e.target) && !e.target.closest('[data-do="avatar"]')) close(false);
  });
  document.addEventListener('keydown', e => {
    if (menu.hidden) return;
    if (e.key === 'Escape') { e.preventDefault(); close(); }
    if (e.key === 'Tab') {
      const controls = [...menu.querySelectorAll('button,input')].filter(node => node.getClientRects().length);
      if (e.shiftKey && document.activeElement === controls[0]) { e.preventDefault(); controls.at(-1).focus(); }
      else if (!e.shiftKey && document.activeElement === controls.at(-1)) { e.preventDefault(); controls[0].focus(); }
    }
  });
  const canvas = el('planetFace');
  canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); lost = true; playback(); });
  canvas.addEventListener('webglcontextrestored', () => { lost = false; renderer = null; loadRenderer(); });
  document.addEventListener('visibilitychange', () => { if (!document.hidden) scheduleFit(); playback(); });
  window.addEventListener('resize',scheduleFit);
  window.visualViewport?.addEventListener('resize',scheduleFit);
  new ResizeObserver(scheduleFit).observe(el('hero'), {box:'device-pixel-content-box'});
  watchPixelDensity();
  // Some Chromium windows change DPR without emitting a resize or media-query event.
  setInterval(() => {
    if (planet && renderer && !lost && !document.hidden && window.devicePixelRatio !== drawnDensity) scheduleFit();
  }, 500);
  updateControls();
  showMode();
  restore();
  return {open, toggle:() => menu.hidden ? open() : close()};
})();
