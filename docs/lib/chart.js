// Interactive chart: wheel zoom anchored at the cursor, drag to pan,
// an overview strip for scrubbing, and axes that recompute on every frame.
// Large series are drawn as a min/max envelope per pixel column, so 1M points
// stay interactive.

const PAD = { left: 64, right: 12, top: 10, bottom: 26 };
const OVERVIEW_H = 22;
const RAIL_H = 12;      // clickable marker rail under the overview
const RAIL_GAP = 5;
const MIN_SPAN = 4;

function niceStep(span, target) {
  const raw = span / Math.max(1, target);
  const mag = Math.pow(10, Math.floor(Math.log10(raw || 1)));
  const norm = raw / mag;
  const mult = norm >= 5 ? 10 : norm >= 2 ? 5 : norm >= 1 ? 2 : 1;
  return mult * mag;
}

// Precision follows the tick step, otherwise neighbouring labels collide:
// with step 500 both 101500 and 102000 used to print as "102k".
function fmtTick(v, step) {
  const abs = Math.abs(v);
  const dec = (unit) => {
    const r = step / unit;
    if (r >= 100) return 0;
    if (r >= 10) return 1;
    if (r >= 1) return 1;
    if (r >= 0.1) return 2;
    return 3;
  };
  if (abs >= 1e9) return (v / 1e9).toFixed(dec(1e9)) + 'B';
  if (abs >= 1e6) return (v / 1e6).toFixed(dec(1e6)) + 'M';
  if (abs >= 1e4) return (v / 1e3).toFixed(dec(1e3)) + 'k';
  if (step < 0.01) return v.toFixed(3);
  if (step < 1) return v.toFixed(2);
  if (step < 10) return v.toFixed(1);
  return v.toFixed(0);
}

export class Chart {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.data = null;
    this.title = '';
    this.x0 = 0;
    this.x1 = 1;
    this.drag = null;
    this.pointers = new Map();
    this.hover = null;
    this.markers = [];
    this._onView = null;
    this._bind();
  }

  // ---- public ---------------------------------------------------------------
  setData(values, title = '') {
    this.data = values && values.length ? values : null;
    this.title = title;
    if (this.data) {
      this.x0 = 0;
      this.x1 = this.data.length - 1;
    }
    this.draw();
  }

  // Jump to a region: it fills ~90% of the plot width, centred.
  focus(start, end) {
    if (!this.data) return;
    const n = this.data.length;
    const width = Math.max(2, end - start);
    const span = Math.max(MIN_SPAN, Math.min(n - 1, width / 0.9));
    const center = (start + end) / 2;
    this.x0 = center - span / 2;
    this.x1 = this.x0 + span;
    this._clamp();
    this.draw();
  }

  reset() {
    if (!this.data) return;
    this.x0 = 0;
    this.x1 = this.data.length - 1;
    this.draw();
  }

  onViewChange(fn) { this._onView = fn; }

  // Bands drawn behind the series: { start, end, color, label }.
  setMarkers(list) {
    this.markers = Array.isArray(list) ? list : [];
    if (this.data) this.draw();
  }

  setHint(text) { this.hint = text; if (this.data) this.draw(); }

  // ---- geometry -------------------------------------------------------------
  _layout() {
    const dpr = window.devicePixelRatio || 1;
    const cssW = this.canvas.clientWidth || 900;
    const cssH = this.canvas.clientHeight || 220;
    if (this.canvas.width !== Math.round(cssW * dpr) || this.canvas.height !== Math.round(cssH * dpr)) {
      this.canvas.width = Math.round(cssW * dpr);
      this.canvas.height = Math.round(cssH * dpr);
    }
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const plotW = Math.max(1, cssW - PAD.left - PAD.right);
    const plotH = Math.max(40, cssH - PAD.top - PAD.bottom - OVERVIEW_H - RAIL_H - 34);
    return { cssW, cssH, plotW, plotH };
  }

  _span() { return Math.max(1e-9, this.x1 - this.x0); }

  _xToIdx(px, plotW) {
    return this.x0 + (px / plotW) * this._span();
  }

  _idxToX(idx, plotW) {
    return ((idx - this.x0) / this._span()) * plotW;
  }

  _yRange() {
    const d = this.data;
    const a = Math.max(0, Math.floor(this.x0));
    const b = Math.min(d.length - 1, Math.ceil(this.x1));
    let mn = Infinity;
    let mx = -Infinity;
    const step = Math.max(1, Math.floor((b - a) / 4096));
    for (let i = a; i <= b; i += step) {
      const v = d[i];
      if (!Number.isFinite(v)) continue;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    if (!Number.isFinite(mn)) { mn = 0; mx = 1; }
    if (mx === mn) { mx = mn + 1; mn = mn - 1; }
    const pad = (mx - mn) * 0.06;
    return { mn: mn - pad, mx: mx + pad };
  }

  // ---- interactions ---------------------------------------------------------
  _bind() {
    const c = this.canvas;

    c.addEventListener('wheel', (e) => {
      if (!this.data) return;
      e.preventDefault();
      const rect = c.getBoundingClientRect();
      const { plotW } = this._layout();
      const px = Math.min(plotW, Math.max(0, e.clientX - rect.left - PAD.left));
      const anchor = this._xToIdx(px, plotW);
      const factor = Math.exp(-e.deltaY * 0.0015);
      const span = this._span();
      const maxSpan = this.data.length - 1;
      let newSpan = span / factor;
      newSpan = Math.max(MIN_SPAN, Math.min(maxSpan, newSpan));

      const leftFrac = (anchor - this.x0) / span;
      this.x0 = anchor - leftFrac * newSpan;
      this.x1 = this.x0 + newSpan;
      this._clamp();
      this.draw();
    }, { passive: false });

    c.addEventListener('pointerdown', (e) => {
      if (!this.data) return;
      try { c.setPointerCapture(e.pointerId); } catch { /* synthetic events */ }
      this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      const rect = c.getBoundingClientRect();
      const y = e.clientY - rect.top;
      const { cssH, plotH } = this._layout();
      const railY = PAD.top + plotH + 22 + OVERVIEW_H + RAIL_GAP;
      if (y >= railY - 2 && y <= railY + RAIL_H + 2) {
        const hit = this._hitMarker(e.clientX - rect.left);
        if (hit) {
          this.focus(hit.start, hit.end);
          this.drag = null;
          return;
        }
      }
      const inOverview = y > PAD.top + plotH + 6 && y < railY - 3;
      if (inOverview) {
        this._scrubTo(e.clientX - rect.left);
        this.drag = { mode: 'overview' };
      } else {
        this.drag = { mode: 'pan', x: e.clientX, x0: this.x0, x1: this.x1 };
      }
      this.draw();
    });

    c.addEventListener('pointermove', (e) => {
      if (!this.data) return;
      const rect = c.getBoundingClientRect();
      if (this.pointers.has(e.pointerId)) this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      // two-pointer pinch
      if (this.pointers.size === 2) {
        const [a, b] = [...this.pointers.values()];
        const dist = Math.abs(a.x - b.x);
        if (this._pinch && dist > 0) {
          const factor = dist / this._pinch;
          const mid = (a.x + b.x) / 2 - rect.left - PAD.left;
          const { plotW } = this._layout();
          const anchor = this._xToIdx(Math.max(0, Math.min(plotW, mid)), plotW);
          const span = this._span();
          const newSpan = Math.max(MIN_SPAN, Math.min(this.data.length - 1, span / factor));
          const frac = (anchor - this.x0) / span;
          this.x0 = anchor - frac * newSpan;
          this.x1 = this.x0 + newSpan;
          this._clamp();
          this._pinch = dist;
          this.draw();
        } else {
          this._pinch = dist;
        }
        return;
      }
      this._pinch = null;

      if (this.drag?.mode === 'pan') {
        const { plotW } = this._layout();
        const dx = e.clientX - this.drag.x;
        const shift = (-dx / plotW) * (this.drag.x1 - this.drag.x0);
        this.x0 = this.drag.x0 + shift;
        this.x1 = this.drag.x1 + shift;
        this._clamp();
        this.draw();
        return;
      }
      if (this.drag?.mode === 'overview') {
        this._scrubTo(e.clientX - rect.left);
        this.draw();
        return;
      }

      this.hover = { x: e.clientX - rect.left, y: e.clientY - rect.top };
      const railTop = PAD.top + plotH + 22 + OVERVIEW_H + RAIL_GAP;
      this.canvas.style.cursor = (this.hover.y >= railTop - 2 && this.hover.y <= railTop + RAIL_H + 2)
        ? 'pointer' : 'default';
      this.draw();
    });

    const end = (e) => {
      this.pointers.delete(e.pointerId);
      this._pinch = null;
      this.drag = null;
      this.draw();
    };
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);

    c.addEventListener('pointerleave', () => {
      this.hover = null;
      this.draw();
    });

    c.addEventListener('dblclick', () => this.reset());
  }

  // CSS-space point of the i-th rail marker, for tests and tooltips.
  markerPoint(i) {
    const { plotH } = this._layout();
    const h = (this._markerHits || [])[i];
    if (!h) return null;
    return {
      x: (h.x0 + h.x1) / 2,
      y: PAD.top + plotH + 22 + OVERVIEW_H + RAIL_GAP + RAIL_H / 2,
      start: h.start,
      end: h.end,
    };
  }

  _hitMarker(cssX) {
    let best = null;
    let bestD = 10;
    for (const h of this._markerHits || []) {
      const cx = (h.x0 + h.x1) / 2;
      const d = Math.abs(cssX - cx);
      if (d < bestD) { bestD = d; best = h; }
    }
    return best;
  }

  _clamp() {
    const n = this.data.length;
    const span = this._span();
    const maxSpan = n - 1;
    if (span >= maxSpan) {
      this.x0 = 0;
      this.x1 = maxSpan;
      return;
    }
    if (this.x0 < 0) { this.x1 -= this.x0; this.x0 = 0; }
    if (this.x1 > maxSpan) { this.x0 -= this.x1 - maxSpan; this.x1 = maxSpan; }
    if (this.x0 < 0) this.x0 = 0;
  }

  _scrubTo(cssX) {
    const { plotW } = this._layout();
    const span = this._span();
    const center = ((cssX - PAD.left) / plotW) * (this.data.length - 1);
    this.x0 = center - span / 2;
    this.x1 = this.x0 + span;
    this._clamp();
  }

  // ---- drawing --------------------------------------------------------------
  draw() {
    const ctx = this.ctx;
    const { cssW, cssH, plotW, plotH } = this._layout();
    const d = this.data;

    ctx.clearRect(0, 0, cssW, cssH);
    ctx.fillStyle = '#0e1117';
    ctx.fillRect(0, 0, cssW, cssH);

    if (!d) {
      ctx.fillStyle = '#5f6b7d';
      ctx.font = '13px system-ui';
      ctx.textAlign = 'left';
      ctx.fillText(this.title || '', 16, plotH / 2 + PAD.top);
      return;
    }

    const { mn, mx } = this._yRange();
    const yOf = (v) => PAD.top + (1 - (v - mn) / (mx - mn)) * plotH;
    const xOf = (idx) => PAD.left + this._idxToX(idx, plotW);

    // grid + y ruler
    const yStep = niceStep(mx - mn, 5);
    ctx.font = '11px ui-monospace, Consolas, monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let v = Math.ceil(mn / yStep) * yStep; v <= mx; v += yStep) {
      const y = yOf(v);
      ctx.strokeStyle = Math.abs(v) < yStep * 1e-6 ? '#2d3348' : '#1a1f2e';
      ctx.beginPath();
      ctx.moveTo(PAD.left, y);
      ctx.lineTo(PAD.left + plotW, y);
      ctx.stroke();
      ctx.fillStyle = '#8b98a9';
      ctx.fillText(fmtTick(v, yStep), PAD.left - 8, y);
    }

    // x ruler (index space)
    const xStep = Math.max(1, niceStep(this._span(), 7));
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (let i = Math.ceil(this.x0 / xStep) * xStep; i <= this.x1; i += xStep) {
      const x = xOf(i);
      if (x < PAD.left + 2 || x > PAD.left + plotW - 26) continue;
      ctx.strokeStyle = '#1a1f2e';
      ctx.beginPath();
      ctx.moveTo(x, PAD.top);
      ctx.lineTo(x, PAD.top + plotH);
      ctx.stroke();
      ctx.fillStyle = '#8b98a9';
      ctx.fillText(fmtTick(i, xStep), x, PAD.top + plotH + 6);
    }

    // markers behind the series
    if (this.markers.length) {
      for (const mk of this.markers) {
        const x0 = Math.max(PAD.left, xOf(mk.start));
        const x1 = Math.min(PAD.left + plotW, xOf(mk.end));
        if (x1 <= x0) continue;
        ctx.fillStyle = mk.color || 'rgba(78,161,255,0.18)';
        ctx.fillRect(x0, PAD.top, Math.max(1, x1 - x0), plotH);
        if (mk.label) {
          ctx.fillStyle = mk.textColor || '#9fb4cc';
          ctx.font = '10px system-ui';
          ctx.textAlign = 'left';
          ctx.textBaseline = 'top';
          ctx.fillText(mk.label, Math.min(x0 + 3, PAD.left + plotW - 40), PAD.top + 3);
        }
      }
    }

    // series: envelope for wide views, polyline when zoomed in
    const a = Math.max(0, Math.floor(this.x0));
    const b = Math.min(d.length - 1, Math.ceil(this.x1));
    const span = this._span();
    ctx.save();
    ctx.beginPath();
    ctx.rect(PAD.left, PAD.top, plotW, plotH);
    ctx.clip();
    ctx.strokeStyle = '#4ea1ff';
    ctx.lineWidth = 1.2;

    if (span > plotW * 2) {
      const cols = Math.max(1, Math.floor(plotW));
      ctx.beginPath();
      for (let c = 0; c < cols; c++) {
        const i0 = Math.floor(this.x0 + (c / cols) * span);
        const i1 = Math.floor(this.x0 + ((c + 1) / cols) * span);
        let lo = Infinity;
        let hi = -Infinity;
        for (let i = Math.max(a, i0); i <= Math.min(b, i1); i++) {
          const v = d[i];
          if (!Number.isFinite(v)) continue;
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
        if (!Number.isFinite(lo)) continue;
        ctx.moveTo(PAD.left + c + 0.5, yOf(lo));
        ctx.lineTo(PAD.left + c + 0.5, yOf(hi));
      }
      ctx.stroke();
    } else {
      ctx.beginPath();
      let started = false;
      for (let i = a; i <= b; i++) {
        if (!Number.isFinite(d[i])) { started = false; continue; }
        const x = xOf(i);
        const y = yOf(d[i]);
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    ctx.restore();

    // hover crosshair + value readout
    if (this.hover && this.hover.x > PAD.left && this.hover.x < PAD.left + plotW
        && this.hover.y > PAD.top && this.hover.y < PAD.top + plotH) {
      const idx = Math.round(this._xToIdx(this.hover.x - PAD.left, plotW));
      const val = d[Math.max(0, Math.min(d.length - 1, idx))];
      ctx.strokeStyle = '#3a4459';
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(this.hover.x, PAD.top);
      ctx.lineTo(this.hover.x, PAD.top + plotH);
      ctx.moveTo(PAD.left, this.hover.y);
      ctx.lineTo(PAD.left + plotW, this.hover.y);
      ctx.stroke();
      ctx.setLineDash([]);
      const label = `i=${idx} · v=${val.toFixed(4)}`;
      ctx.font = '11px ui-monospace, Consolas, monospace';
      const tw = ctx.measureText(label).width;
      const bx = Math.min(this.hover.x + 8, PAD.left + plotW - tw - 10);
      ctx.fillStyle = 'rgba(17,21,29,0.92)';
      ctx.fillRect(bx - 4, PAD.top + 4, tw + 8, 18);
      ctx.fillStyle = '#cfd9e6';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, bx, PAD.top + 13);
    }

    // overview strip: whole series + draggable viewport window
    const oy = PAD.top + plotH + 22;
    const oh = OVERVIEW_H;
    let gmn = Infinity;
    let gmx = -Infinity;
    const gstep = Math.max(1, Math.floor(d.length / 4096));
    for (let i = 0; i < d.length; i += gstep) {
      const v = d[i];
      if (v < gmn) gmn = v;
      if (v > gmx) gmx = v;
    }
    if (!Number.isFinite(gmn)) { gmn = 0; gmx = 1; }
    if (gmx === gmn) gmx = gmn + 1;
    const oyOf = (v) => oy + oh - 1 - ((v - gmn) / (gmx - gmn)) * (oh - 2);

    ctx.fillStyle = '#0a0d13';
    ctx.fillRect(PAD.left, oy, plotW, oh);
    ctx.strokeStyle = '#31405a';
    ctx.lineWidth = 1;
    ctx.beginPath();
    const perCol = d.length / plotW;
    for (let c = 0; c < plotW; c++) {
      const i0 = Math.floor(c * perCol);
      const i1 = Math.min(d.length - 1, Math.floor((c + 1) * perCol));
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = i0; i <= i1; i++) {
        const v = d[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      if (!Number.isFinite(lo)) continue;
      ctx.moveTo(PAD.left + c + 0.5, oyOf(lo));
      ctx.lineTo(PAD.left + c + 0.5, oyOf(hi));
    }
    ctx.stroke();

    const wx0 = PAD.left + (this.x0 / (d.length - 1)) * plotW;
    const wx1 = PAD.left + (this.x1 / (d.length - 1)) * plotW;
    const wwid = Math.max(3, wx1 - wx0);
    // dim everything outside the window, so the window itself reads as "current"
    ctx.fillStyle = 'rgba(5,8,12,0.55)';
    ctx.fillRect(PAD.left, oy, Math.max(0, wx0 - PAD.left), oh);
    ctx.fillRect(wx0 + wwid, oy, Math.max(0, PAD.left + plotW - wx0 - wwid), oh);
    ctx.fillStyle = 'rgba(124,192,255,0.30)';
    ctx.fillRect(wx0, oy, wwid, oh);
    ctx.strokeStyle = '#9ed0ff';
    ctx.lineWidth = 2;
    ctx.strokeRect(wx0 + 1, oy + 1, Math.max(1, wwid - 2), oh - 2);
    ctx.lineWidth = 1;
    // edge handles
    ctx.fillStyle = '#cfe4ff';
    ctx.fillRect(wx0, oy, 2, oh);
    ctx.fillRect(wx0 + wwid - 2, oy, 2, oh);

    // clickable rail: one tick per marker, separate from the viewport window
    const railY = oy + oh + RAIL_GAP;
    ctx.fillStyle = '#0a0d13';
    ctx.fillRect(PAD.left, railY, plotW, RAIL_H);
    this._markerHits = [];
    for (const mk of this.markers) {
      if (!mk.dot) continue;
      const cx = PAD.left + (((mk.start + mk.end) / 2) / (d.length - 1)) * plotW;
      const w = Math.max(5, Math.min(14, ((mk.end - mk.start) / (d.length - 1)) * plotW));
      ctx.fillStyle = mk.dot;
      ctx.globalAlpha = 0.9;
      ctx.fillRect(Math.round(cx) - w / 2, railY, w, RAIL_H);
      ctx.globalAlpha = 1;
      this._markerHits.push({ x0: cx - w / 2, x1: cx + w / 2, start: mk.start, end: mk.end });
    }

    if (this.hint) {
      ctx.fillStyle = '#5f6b7d';
      ctx.font = '10px system-ui';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'bottom';
      ctx.fillText(this.hint, PAD.left, railY + RAIL_H + 11);
    }
  }
}
