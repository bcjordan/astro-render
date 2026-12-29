/* <provenance-viewer src="objects.json"></provenance-viewer>
   A flat picture viewer: choose an object, choose a view, wipe between two views, read the sources.
   No dependencies and no requests beyond the list and its pictures. MIT licence.

   Attributes: src (address of the list), object (id to open), view (number from 1), deep-link (keep
   the page address in step), open (start with the provenance table open), compare (number of the
   view to wipe against from the start), max-height (of the picture, in pixels).
   The list can also sit inside the element as <script type="application/json">, which works from disk.
   Events: "viewchange", detail {object, view, kind}; "viewererror", detail the reason in words.
   Page styles can set --viewer-ink, --viewer-dim, --viewer-black, --viewer-line (hairlines),
   --viewer-control (borders of buttons and the slider), --viewer-font and --viewer-mono. */
(() => {
  'use strict';

  const GROUP = {measured: 'From telescope data', simulated: 'Simulated'};
  const lead = v => v.kind === 'simulated' ? 'Simulated. No telescope data.'
    : 'From telescope data.' + (v.retouched ? ' Retouched: ' + v.retouched + '.' : '');
  const short = v => GROUP[v.kind].toLowerCase() + (v.retouched ? ', retouched' : '');
  const COLUMNS = [['telescope', 'Telescope'], ['programme', 'Programme'], ['instrument', 'Instrument'],
    ['filters', 'Filters'], ['dates', 'Dates']];
  const FILM = /\.(mp4|webm|mov)\b/i;
  const KEEP = 8; // pictures and films held in the page at once

  const CSS = `
    :host{display:block;color:var(--viewer-ink,rgb(214 208 196));background:var(--viewer-black,rgb(5 6 8));
      font:400 14px/1.5 var(--viewer-font,"Helvetica Neue",Arial,sans-serif);
      /* Private names. A page may write --viewer-line:var(--line), so using --line here would make a loop. */
      --pv-line:var(--viewer-line,rgb(214 208 196 / .2));--pv-dim:var(--viewer-dim,rgb(158 153 143));
      --pv-control:var(--viewer-control,rgb(132 127 117))}
    :host([hidden]){display:none}
    *{box-sizing:border-box;margin:0}
    button,summary{font:inherit;color:inherit;background:none;border:0;padding:0;cursor:pointer;-webkit-tap-highlight-color:transparent}
    :focus{outline:none}
    :focus-visible{outline:1px solid var(--viewer-ink,rgb(214 208 196));outline-offset:3px}
    .objects{display:flex;flex-wrap:wrap;gap:0 24px;padding:0 0 8px}
    .objects button{min-height:44px;min-width:44px;padding:0;color:var(--pv-dim)}
    .objects button[aria-checked=true]{color:inherit;text-decoration:underline;text-decoration-thickness:1px;text-underline-offset:7px}
    .stage{position:relative;overflow:hidden;height:var(--height,60vh);touch-action:pan-y;user-select:none;-webkit-user-select:none}
    .side{position:absolute;inset:0;overflow:hidden;isolation:isolate;background:var(--viewer-black,rgb(5 6 8))}
    .field{position:absolute;top:0;left:calc(50% - var(--height,60vh) / 2);height:100%;aspect-ratio:1}
    .field>*{position:absolute;display:block;opacity:0;transition:opacity .35s;-webkit-user-drag:none;pointer-events:none;mix-blend-mode:lighten}
    .field>.on{opacity:1}
    .wiping .stage{cursor:ew-resize}
    .rule{position:absolute;top:0;bottom:0;width:1px;background:currentColor;pointer-events:none;display:none}
    .wiping .rule{display:block}
    .ends{display:none;justify-content:space-between;gap:16px;padding:8px 0 0;color:var(--pv-dim);font-size:13px}
    .wiping .ends{display:flex}
    input[type=range]{display:none;-webkit-appearance:none;appearance:none;width:100%;height:44px;background:none;cursor:ew-resize;margin:0}
    .wiping input[type=range]{display:block}
    input::-webkit-slider-runnable-track{height:2px;background:var(--pv-control)}
    input::-moz-range-track{height:2px;background:var(--pv-control)}
    input::-webkit-slider-thumb{-webkit-appearance:none;width:4px;height:22px;margin-top:-10px;background:currentColor;border:0;border-radius:0}
    input::-moz-range-thumb{width:4px;height:22px;background:currentColor;border:0;border-radius:0}
    .bar{display:flex;flex-wrap:wrap;align-items:flex-end;gap:12px 28px;padding:16px 0 0}
    .group{min-width:0}
    .group span{display:block;font-size:12px;color:var(--pv-dim);padding-bottom:5px}
    .strip{display:flex;border:1px solid var(--pv-control)}
    .strip button{min-height:44px;min-width:44px;padding:7px 14px;color:var(--pv-dim);white-space:nowrap}
    .strip button+button{border-left:1px solid var(--pv-control)}
    .strip button[aria-checked=true]{color:var(--viewer-black,rgb(5 6 8));background:var(--viewer-ink,rgb(214 208 196))}
    .tools{margin-left:auto;display:flex;gap:20px}
    .tools button{min-height:44px;min-width:44px;color:var(--pv-dim);text-decoration:underline;text-decoration-thickness:1px;text-underline-offset:4px;text-decoration-color:var(--pv-control)}
    .tools button:hover,.tools button[aria-pressed=true],.objects button:hover,.strip button[aria-checked=false]:hover{color:inherit}
    .caption{max-width:68ch;padding:16px 0 0;min-height:5.6em}
    .caption b{font-weight:500}
    details{margin-top:14px;border-top:1px solid var(--pv-line)}
    summary{min-height:44px;padding:11px 0;list-style:none;color:var(--pv-dim)}
    summary::-webkit-details-marker{display:none}
    summary::after{content:" +"}details[open] summary::after{content:" \\2212"}
    details[open] summary,summary:hover{color:inherit}
    table{width:100%;border-collapse:collapse;font:400 12.5px/1.5 var(--viewer-mono,ui-monospace,Menlo,Consolas,monospace);font-variant-numeric:tabular-nums}
    caption{text-align:left;padding:10px 0 4px;font:400 13px/1.5 var(--viewer-font,"Helvetica Neue",Arial,sans-serif)}
    th,td{text-align:left;vertical-align:top;padding:7px 18px 7px 0;border-top:1px solid var(--pv-line);font-weight:400;overflow-wrap:anywhere}
    th{color:var(--pv-dim)}td:last-child,th:last-child{padding-right:0}
    td:nth-child(2){white-space:nowrap}
    .narrow thead{display:none}
    .narrow td{display:grid;grid-template-columns:104px 1fr;gap:12px;border:0;padding:3px 0;white-space:normal!important}
    .narrow td::before{content:attr(data-name);color:var(--pv-dim)}
    .narrow tr{display:block;border-top:1px solid var(--pv-line);padding:8px 0}
    .narrow .strip button{padding:7px 10px}
    .narrow .tools{margin-left:0}
    .fault{padding:32px 0;max-width:60ch;white-space:pre-line}
    .missing{position:absolute;inset:0;display:grid;place-items:center;padding:24px;text-align:center;pointer-events:none}
    .missing[hidden]{display:none}
    @media (prefers-reduced-motion:reduce){.field>*{transition:none}}`;

  function make(tag, props, ...children) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(props || {})) {
      if (v == null) continue;
      if (k in e && typeof v !== 'string' || k === 'className' || k === 'textContent') e[k] = v;
      else e.setAttribute(k, v);
    }
    e.append(...children);
    return e;
  }

  /* The same rules as "astro-render viewer-check", in the same words. A test compares the two. */
  function unsafe(src) {
    if (/^https:\/\/[^/\\\s]/.test(src)) return '';
    if (/[\\%?#\x00-\x1f]/.test(src)) return 'contains a character that a plain path cannot hold';
    if (/^(\/|[a-z][a-z0-9+.-]*:)/i.test(src)) return 'must be a path inside the assets folder or an https address';
    return src.split('/').includes('..') ? 'leaves the assets folder' : '';
  }

  function checkSources(at, v) {
    const sources = v.sources || [];
    if (v.kind !== 'measured') return sources.some(s => s.telescope) ? [at + ': a simulated picture must not list a telescope'] : [];
    if (!sources.length) return [at + ': a measured picture must name its sources'];
    return sources.flatMap((s, i) => {
      const missing = COLUMNS.map(c => c[0]).filter(c => !String(s[c] || '').trim());
      return missing.length ? [at + ', source ' + (i + 1) + ': ' + missing.join(', ') + ' missing'] : [];
    });
  }

  function checkView(at, v) {
    const bad = ['label', 'src', 'title', 'text'].filter(k => !v[k]).map(k => at + ': ' + k + ' is missing');
    if (!Object.hasOwn(GROUP, v.kind || '')) bad.push(at + ': kind must be measured or simulated');
    bad.push(...checkSources(at, v));
    if (/^\s*(measured|simulated|from telescope data)\b/i.test(v.text || '')) bad.push(at + ': the text must not open with the kind; the page adds it');
    if (v.retouched && v.kind !== 'measured') bad.push(at + ': only a measured picture can be marked as retouched');
    const frame = v.frame || [0, 0, 1, 1];
    if (frame.length !== 4 || Math.min(frame[2], frame[3]) <= 0) bad.push(at + ': frame must be [x, y, width, height]');
    const why = unsafe(v.src || '');
    return why ? [...bad, at + ': src ' + why] : bad;
  }

  function check(data) {
    const objects = data.objects || [];
    if (!objects.length) return ['no objects'];
    const bad = [], ids = new Set();
    objects.forEach((o, i) => {
      const id = o.id || '', who = id || 'object ' + (i + 1);
      if (!/^[a-z][a-z0-9-]*$/.test(id)) bad.push(who + ': id must be lower-case letters, digits and hyphens, starting with a letter');
      if (ids.has(id)) bad.push(who + ': id used twice');
      ids.add(id);
      if (!o.name) bad.push(who + ': name is missing');
      const views = o.views || [];
      if (!views.length) bad.push(who + ': has no views');
      views.forEach((v, j) => bad.push(...checkView(who + ', view ' + (j + 1), v)));
    });
    return bad;
  }

  class ProvenanceViewer extends HTMLElement {
    static check(data) { return check(data); }

    connectedCallback() {
      if (this.started) { this.listen(true); if (this.root) this.draw(); return; }
      this.started = true;
      this.attachShadow({mode: 'open'});
      if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', () => this.start(), {once: true});
      else this.start();
    }

    disconnectedCallback() {
      this.shadowRoot.querySelectorAll('video').forEach(v => v.pause());
      this.listen(false);
    }

    /* The page address outlives the element, so the listener is taken off when it leaves the page. */
    listen(on) {
      if (!this.hasAttribute('deep-link') || !this.root) return;
      this.follow ||= () => { const a = this.address(); if (a) this.go(a.object, a.view); };
      (on ? addEventListener : removeEventListener)('hashchange', this.follow);
    }

    async start() {
      this.shadowRoot.append(make('style', {textContent: CSS}));
      try {
        const inline = this.querySelector('script[type="application/json"]');
        let data, base = document.baseURI;
        if (inline) data = JSON.parse(inline.textContent);
        else {
          const address = new URL(this.getAttribute('src') || 'objects.json', document.baseURI);
          if (address.protocol === 'file:') throw Error('Browsers block data files on pages opened from disk. Put the list inside the element, or serve the folder with "python3 -m http.server".');
          const reply = await fetch(address);
          if (!reply.ok) throw Error(address.pathname + ' was not found (' + reply.status + ').');
          data = await reply.json();
          base = address;
        }
        const bad = check(data);
        if (bad.length) throw Error('The list has problems:\n' + bad.join('\n'));
        this.assets = new URL(data.assets == null ? 'assets/' : data.assets, base);
        if (!this.assets.pathname.endsWith('/')) this.assets.pathname += '/';
        this.objects = data.objects;
        this.build();
      } catch (e) {
        const why = e instanceof SyntaxError ? 'The list is not valid JSON: ' + e.message : e.message;
        this.shadowRoot.append(make('p', {className: 'fault', role: 'alert', textContent: 'The viewer could not start. ' + why}));
        this.dispatchEvent(new CustomEvent('viewererror', {detail: why, bubbles: true}));
      }
    }

    build() {
      this.calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
      this.paused = this.calm;
      this.object = 0; this.view = 0; this.left = 0; this.wipe = false; this.cutAt = .5;
      this.cache = new Map();

      this.names = make('div', {className: 'objects', role: 'radiogroup', 'aria-label': 'Object'});
      this.objects.forEach((o, i) => this.names.append(make('button', {type: 'button', role: 'radio', textContent: o.label || o.name, onclick: () => this.go(i, this.view)})));
      this.names.hidden = this.objects.length < 2;
      this.leftField = make('div', {className: 'field'});
      this.rightField = make('div', {className: 'field'});
      this.leftSide = make('div', {className: 'side'}, this.leftField);
      this.rule = make('div', {className: 'rule'});
      this.missing = make('p', {className: 'missing', role: 'alert', hidden: true});
      this.stage = make('div', {className: 'stage', role: 'img'}, make('div', {className: 'side'}, this.rightField), this.leftSide, this.rule);
      const frame = make('div', {}, this.stage);
      frame.style.position = 'relative';
      frame.append(this.missing); // outside the stage, whose role hides its children from screen readers
      this.range = make('input', {type: 'range', min: '0', max: '100', value: '50', 'aria-label': 'Wipe position', oninput: () => this.cut(this.range.value / 100)});
      this.leftName = make('span'); this.rightName = make('span');
      this.groups = make('div', {className: 'bar'});
      this.compareButton = make('button', {type: 'button', textContent: 'Compare', onclick: () => this.compare(!this.wipe)});
      this.playButton = make('button', {type: 'button', onclick: () => { this.paused = !this.paused; this.draw(); }});
      this.tools = make('div', {className: 'tools'}, this.playButton, this.compareButton);
      this.caption = make('p', {className: 'caption', 'aria-live': 'polite'});
      this.table = make('div');
      this.details = make('details', {open: this.hasAttribute('open')}, make('summary', {textContent: 'Provenance'}), this.table);
      this.root = make('div', {}, this.names, frame, make('div', {className: 'ends'}, this.leftName, this.rightName), this.range, this.groups, this.caption, this.details);
      this.shadowRoot.append(this.root);

      const drag = e => { const r = this.stage.getBoundingClientRect(); this.cut((e.clientX - r.left) / r.width); };
      this.stage.addEventListener('pointerdown', e => { if (!this.wipe) return; this.stage.setPointerCapture(e.pointerId); drag(e); });
      this.stage.addEventListener('pointermove', e => { if (this.wipe && this.stage.hasPointerCapture(e.pointerId)) drag(e); });
      this.root.addEventListener('keydown', e => this.key(e));
      new ResizeObserver(() => this.fit()).observe(this);

      const link = this.hasAttribute('deep-link') && this.address();
      const wanted = this.objects.findIndex(o => o.id === this.getAttribute('object'));
      if (this.isConnected) this.listen(true);
      this.fit();
      if (link) this.go(link.object, link.view);
      else this.go(Math.max(wanted, 0), (Number(this.getAttribute('view')) || 1) - 1);
      const against = Number(this.getAttribute('compare')) - 1;
      if (this.views[against] && against !== this.view) this.compare(true, against);
      this.toggleAttribute('ready', true);
    }

    address() {
      const [id, n] = location.hash.slice(1).split('/');
      const object = this.objects.findIndex(o => o.id === id);
      return object < 0 ? null : {object, view: (Number(n) || 1) - 1};
    }

    /* The picture field is a square, so every view of an object stays registered. */
    fit() {
      const w = this.clientWidth;
      this.root.classList.toggle('narrow', w < 620);
      const tallest = Number(this.getAttribute('max-height')) || Math.max(320, innerHeight * .72);
      this.stage.style.setProperty('--height', Math.round(Math.min(w, tallest)) + 'px');
    }

    get views() { return this.objects[this.object].views; }

    go(object, view) {
      const changed = object !== this.object || !this.groups.children.length;
      this.object = object;
      const next = Math.max(0, Math.min(this.views.length - 1, view));
      if (changed) this.left = 0;
      else if (next !== this.view && this.view !== this.left && !this.wipe) this.left = this.view;
      this.view = next;
      if (this.left === this.view) this.left = this.view ? 0 : Math.min(1, this.views.length - 1);
      if (changed) this.strip();
      this.draw();
      if (this.hasAttribute('deep-link')) history.replaceState(null, '', '#' + this.objects[object].id + '/' + (this.view + 1));
      const v = this.views[this.view];
      this.dispatchEvent(new CustomEvent('viewchange', {detail: {object: this.objects[object].id, view: this.view + 1, kind: v.kind}, bubbles: true}));
    }

    compare(on, left) {
      if (left != null) this.left = left;
      this.wipe = on && this.views.length > 1;
      this.draw();
      this.cut(this.cutAt);
    }

    cut(x) {
      this.cutAt = Math.max(0, Math.min(1, x));
      const p = this.cutAt * 100;
      this.leftSide.style.clipPath = 'inset(0 ' + (100 - p) + '% 0 0)';
      this.rule.style.left = p + '%';
      this.range.value = p;
    }

    /* Measured and simulated views sit in separate, named groups. */
    strip() {
      this.buttons = [];
      const groups = [];
      this.views.forEach((v, i) => {
        const b = make('button', {type: 'button', role: 'radio', textContent: v.label, onclick: () => this.go(this.object, i)});
        this.buttons.push(b);
        const last = groups[groups.length - 1];
        if (last && last.kind === v.kind) last.box.append(b);
        else groups.push({kind: v.kind, box: make('div', {className: 'strip', role: 'radiogroup', 'aria-label': GROUP[v.kind]}, b)});
      });
      this.groups.replaceChildren(...groups.map(g => make('div', {className: 'group'}, make('span', {textContent: GROUP[g.kind]}), g.box)), this.tools);
    }

    /* One element per view and side. e.ready settles to true or false, never by pretending. */
    picture(object, view, side) {
      const key = object + '/' + view + '/' + side;
      let e = this.cache.get(key);
      if (e) { this.cache.delete(key); this.cache.set(key, e); return e; } // now the most recent
      const v = this.objects[object].views[view], film = FILM.test(v.src), [x, y, w, h] = v.frame || [0, 0, 1, 1];
      e = make(film ? 'video' : 'img', {'aria-hidden': 'true'});
      if (film) { e.muted = true; e.loop = true; e.playsInline = true; e.setAttribute('muted', ''); e.preload = 'auto'; }
      else { e.alt = ''; e.draggable = false; }
      Object.assign(e.style, {left: x * 100 + '%', top: y * 100 + '%', width: w * 100 + '%', height: h * 100 + '%'});
      e.ready = new Promise(done => {
        e.addEventListener(film ? 'loadeddata' : 'load', () => done(true), {once: true});
        e.addEventListener('error', () => done(false), {once: true});
      });
      e.src = new URL(v.src, this.assets).href;
      (side ? this.leftField : this.rightField).append(e);
      this.cache.set(key, e);
      return e;
    }

    forget(key) {
      const e = this.cache.get(key);
      this.cache.delete(key);
      if (e.pause) { e.pause(); e.removeAttribute('src'); e.load(); } // frees the decoder at once
      e.remove();
    }

    /* Drops the pictures used longest ago, but never one that is on screen or on its way. */
    trim() {
      for (const [key, e] of [...this.cache]) {
        if (this.cache.size <= KEEP) return;
        if (!e.classList.contains('on') && e !== this.leftField.wanted && e !== this.rightField.wanted) this.forget(key);
      }
    }

    /* The old picture stays until the new one can be drawn, so the stage never flashes empty. A
       picture that cannot be loaded is taken away and named, and is tried again when next chosen. */
    async show(field, side, object, view) {
      const e = this.picture(object, view, side);
      field.wanted = e;
      field.fault = '';
      this.fault();
      const good = await e.ready;
      if (!good) { const key = object + '/' + view + '/' + side; if (this.cache.get(key) === e) this.forget(key); }
      if (field.wanted !== e) return;
      for (const other of field.children) {
        other.classList.toggle('on', other === e);
        if (other !== e && other.pause) other.pause();
      }
      this.trim();
      if (!good) {
        const v = this.objects[object].views[view];
        field.fault = '“' + v.label + '” could not be loaded (' + v.src + ').';
        this.fault();
        this.dispatchEvent(new CustomEvent('viewererror', {detail: field.fault, bubbles: true}));
      } else if (e.play) { if (this.paused || !this.isConnected) e.pause(); else e.play().catch(() => {}); }
    }

    fault() {
      this.missing.textContent = [this.rightField.fault, this.wipe && this.leftField.fault].filter(Boolean).join('\n');
      this.missing.hidden = !this.missing.textContent;
    }

    draw() {
      const o = this.objects[this.object], v = this.views[this.view], l = this.views[this.left];
      this.names.childNodes.forEach((b, i) => { b.setAttribute('aria-checked', i === this.object); b.tabIndex = i === this.object ? 0 : -1; });
      this.buttons.forEach((b, i) => { b.setAttribute('aria-checked', i === this.view); b.tabIndex = i === this.view ? 0 : -1; });
      this.root.classList.toggle('wiping', this.wipe);
      this.leftSide.hidden = !this.wipe;
      this.compareButton.setAttribute('aria-pressed', this.wipe);
      this.compareButton.textContent = this.wipe ? 'End comparison' : 'Compare with ' + l.label;
      const films = [v, ...(this.wipe ? [l] : [])].some(q => FILM.test(q.src));
      this.playButton.hidden = !films;
      this.playButton.textContent = this.paused ? 'Play' : 'Pause';
      this.leftName.textContent = l.label + ', ' + short(l);
      this.rightName.textContent = v.label + ', ' + short(v);
      this.stage.setAttribute('aria-label', o.name + '. ' + v.title + '. ' + lead(v) + (this.wipe ? ' Compared with ' + l.title + '. ' + lead(l) : ''));
      this.caption.replaceChildren(make('b', {textContent: v.title + '.'}), ' ' + lead(v) + ' ' + v.text);
      this.table.replaceChildren(...(this.wipe ? [l, v] : [v]).map(q => this.sources(q)));
      this.show(this.rightField, 0, this.object, this.view);
      if (this.wipe) this.show(this.leftField, 1, this.object, this.left);
      else { this.leftField.wanted = null; this.leftField.querySelectorAll('video').forEach(e => e.pause()); }
    }

    sources(v) {
      const rows = v.sources || [], tables = rows.filter(r => r.telescope), notes = rows.filter(r => !r.telescope);
      const box = make('div');
      if (tables.length) {
        const head = make('tr', {}, ...COLUMNS.map(c => make('th', {scope: 'col', textContent: c[1]})));
        const body = tables.map(r => make('tr', {}, ...COLUMNS.map(c => make('td', {'data-name': c[1], textContent: r[c[0]] || 'not given'}))));
        box.append(make('table', {}, make('caption', {textContent: v.title + (v.retouched ? '. Retouched: ' + v.retouched + '.' : '')}), make('thead', {}, head), make('tbody', {}, ...body)));
      }
      for (const n of notes) box.append(make('p', {className: 'caption', textContent: (n.name ? n.name + '. ' : '') + (n.detail || '')}));
      return box;
    }

    key(e) {
      if (e.metaKey || e.ctrlKey || e.altKey || e.target === this.range) return;
      const step = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1}[e.key];
      if (!step || e.target.getAttribute('role') !== 'radio') return;
      e.preventDefault();
      if (e.target.parentNode === this.names) {
        const n = this.objects.length;
        this.go((this.object + step + n) % n, this.view);
        this.names.childNodes[this.object].focus();
      } else {
        const n = this.views.length;
        this.go(this.object, (this.view + step + n) % n);
        this.buttons[this.view].focus();
      }
    }
  }

  if (!customElements.get('provenance-viewer')) customElements.define('provenance-viewer', ProvenanceViewer);
})();
