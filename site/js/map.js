// 3D map of the film embeddings: a rotating point cloud on a plain canvas.
// Coordinates come from site/data/map.bin (uint16 x,y,z per film, UMAP of the vectors).

// Rotate centred points by yaw (around y) then pitch (around x); perspective-project to [-1,1].
export function project(p, yaw, pitch, dist = 2.6) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = p[0] * cy + p[2] * sy, z1 = -p[0] * sy + p[2] * cy;
  const y2 = p[1] * cp - z1 * sp, z2 = p[1] * sp + z1 * cp;
  const f = dist / (dist - z2);
  return [x1 * f, y2 * f, z2];
}

// Index of the projected point nearest to (x, y) within r pixels, or -1.
export function pick(screen, x, y, r) {
  let best = -1, bd = r * r;
  for (let i = 0; i < screen.length; i += 3) {
    const dx = screen[i] - x, dy = screen[i + 1] - y, d = dx * dx + dy * dy;
    if (d < bd) { bd = d; best = i / 3; }
  }
  return best;
}

// Zoom by factor k about screen point (px, py), keeping that point fixed. Returns the new view.
export function zoomAbout(view, px, py, cx, cy, k, min = 0.6, max = 12) {
  const zoom = Math.max(min, Math.min(max, view.zoom * k)), r = zoom / view.zoom;
  return { zoom, ox: px - cx - (px - cx - view.ox) * r, oy: py - cy - (py - cy - view.oy) * r };
}

// How many of the best-known films get a label at a given zoom (collisions still skip some).
export const labelCount = (zoom, total) => Math.min(total, Math.round(24 * Math.pow(zoom, 1.6)));

export class FilmMap {
  constructor(canvas, bin, meta, labels, onHover) {
    this.c = canvas; this.ctx = canvas.getContext("2d"); this.meta = meta; this.onHover = onHover;
    const u = new Uint16Array(bin), n = u.length / 3;
    this.n = n; this.pts = [];
    for (let i = 0; i < n; i++) this.pts.push([u[3 * i] / 65535 - .5, -(u[3 * i + 1] / 65535 - .5), u[3 * i + 2] / 65535 - .5]);
    const ctr = [0, 1, 2].map((k) => this.pts.reduce((a, p) => a + p[k], 0) / n);
    // scale so 98% of films sit inside the unit sphere: outliers don't shrink the whole cloud
    const norms = this.pts.map((p) => Math.hypot(p[0] - ctr[0], p[1] - ctr[1], p[2] - ctr[2])).sort((a, b) => a - b);
    const r98 = norms[Math.floor(0.98 * n)];
    this.pts = this.pts.map((p) => p.map((v, k) => (v - ctr[k]) / r98));
    this.labels = labels; this.hits = []; this.marks = []; this.hover = -1;
    this.view = { zoom: 1, ox: 0, oy: 0 };
    this.yaw = 0.6; this.pitch = -0.25; this.targetYaw = null; this.auto = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.screen = new Float32Array(3 * n);
    this.bindInput(); this.resize();
    new ResizeObserver(() => this.resize()).observe(canvas);
    const tick = () => { this.step(); this.draw(); requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  }

  resize() {
    const r = this.c.getBoundingClientRect(), d = devicePixelRatio || 1;
    this.w = r.width; this.h = r.height; this.c.width = r.width * d; this.c.height = r.height * d;
    this.ctx.setTransform(d, 0, 0, d, 0, 0);
  }

  local(e) { const r = this.c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }

  zoomBy(k, px = this.w / 2, py = this.h / 2) { this.view = zoomAbout(this.view, px, py, this.w / 2, this.h / 2, k); }

  reset() { this.view = { zoom: 1, ox: 0, oy: 0 }; }

  bindInput() {
    const ptrs = new Map();  // active pointers: id -> [x, y]
    let drag = null, pinch = null;
    const stop = () => { this.auto = false; this.targetYaw = null; };
    this.c.addEventListener("pointerdown", (e) => {
      try { this.c.setPointerCapture(e.pointerId); } catch { /* pointer already gone (very quick tap) */ }
      stop();
      ptrs.set(e.pointerId, this.local(e));
      if (ptrs.size === 1) drag = { start: this.local(e), yaw: this.yaw, pitch: this.pitch, view: { ...this.view }, moved: false, pan: e.shiftKey };
      if (ptrs.size === 2) {
        const [a, b] = [...ptrs.values()];
        pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), mid: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] };
        if (drag) drag.moved = true;
      }
    });
    this.c.addEventListener("pointermove", (e) => {
      const [x, y] = this.local(e);
      if (!ptrs.has(e.pointerId)) { if (e.pointerType === "mouse") this.setHover(pick(this.screen, x, y, 10)); return; }
      ptrs.set(e.pointerId, [x, y]);
      if (ptrs.size >= 2 && pinch) {  // two fingers: pinch zooms about their midpoint, moving them pans
        const [a, b] = [...ptrs.values()];
        const d = Math.hypot(a[0] - b[0], a[1] - b[1]), mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
        this.view = zoomAbout(this.view, mid[0], mid[1], this.w / 2, this.h / 2, d / pinch.d);
        this.view.ox += mid[0] - pinch.mid[0]; this.view.oy += mid[1] - pinch.mid[1];
        pinch = { d, mid };
      } else if (drag) {
        const dx = x - drag.start[0], dy = y - drag.start[1];
        if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true;
        if (drag.pan || e.shiftKey) { this.view.ox = drag.view.ox + dx; this.view.oy = drag.view.oy + dy; }
        else { this.yaw = drag.yaw + dx * 0.01; this.pitch = Math.max(-1.3, Math.min(1.3, drag.pitch + dy * 0.01)); }
      }
    });
    const up = (e) => {
      ptrs.delete(e.pointerId);
      if (ptrs.size < 2) pinch = null;
      if (ptrs.size === 1 && drag) {  // pinch ended, one finger left: continue from here, no jump
        drag = { start: [...ptrs.values()][0], yaw: this.yaw, pitch: this.pitch, view: { ...this.view }, moved: true, pan: false };
      }
      if (ptrs.size === 0) {
        if (drag && !drag.moved) { const [x, y] = this.local(e); this.setHover(pick(this.screen, x, y, 16)); }
        drag = null;
      }
    };
    this.c.addEventListener("pointerup", up);
    this.c.addEventListener("pointercancel", up);
    this.c.addEventListener("pointerleave", () => { if (!ptrs.size) this.setHover(-1); });
    this.c.addEventListener("wheel", (e) => {
      e.preventDefault(); stop();
      const [x, y] = this.local(e);
      this.zoomBy(Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0015)), x, y);  // ctrlKey = trackpad pinch
    }, { passive: false });
    this.c.addEventListener("dblclick", (e) => { const [x, y] = this.local(e); this.zoomBy(2, x, y); });
  }

  setHover(i) { if (i !== this.hover) { this.hover = i; this.onHover(i); } }

  // Light up result films (in rank order) and turn the map so their centre faces the viewer.
  // `marks` are extra films to ring and name (exact title matches).
  highlight(ids, marks = []) {
    this.hits = ids.slice(0, 5); this.marks = marks;
    const focus = this.hits.length ? this.hits : marks;
    if (!focus.length) return;
    this.view.ox = 0; this.view.oy = 0;
    const c = [0, 1, 2].map((k) => focus.reduce((a, i) => a + this.pts[i][k], 0) / focus.length);
    let t = Math.atan2(-c[0], c[2]);
    while (t - this.yaw > Math.PI) t -= 2 * Math.PI;
    while (t - this.yaw < -Math.PI) t += 2 * Math.PI;
    this.targetYaw = t; this.auto = false;
  }

  step() {
    if (this.targetYaw !== null) {
      this.yaw += (this.targetYaw - this.yaw) * 0.08;
      if (Math.abs(this.targetYaw - this.yaw) < 1e-3) this.targetYaw = null;
    } else if (this.auto) this.yaw += 0.0025;
  }

  draw() {
    const { ctx, w, h } = this, { zoom, ox, oy } = this.view;
    const s = Math.min(w, h) * 0.36 * zoom, cx = w / 2 + ox, cy = h / 2 + oy, grow = Math.min(Math.sqrt(zoom), 2.5);
    const order = new Array(this.n);
    for (let i = 0; i < this.n; i++) {
      const [x, y, z] = project(this.pts[i], this.yaw, this.pitch);
      this.screen[3 * i] = cx + x * s; this.screen[3 * i + 1] = cy - y * s; this.screen[3 * i + 2] = z;
      order[i] = i;
    }
    order.sort((a, b) => this.screen[3 * a + 2] - this.screen[3 * b + 2]);
    ctx.clearRect(0, 0, w, h);
    const hit = new Set(this.hits);
    for (const i of order) {
      if (hit.has(i)) continue;
      const z = this.screen[3 * i + 2], t = (z + 1.2) / 2.4;  // 0 = far, 1 = near
      ctx.fillStyle = `rgba(29,27,23,${0.12 + 0.45 * t})`;
      const r = (0.8 + 1.1 * t) * grow;
      ctx.fillRect(this.screen[3 * i] - r / 2, this.screen[3 * i + 1] - r / 2, r, r);
    }
    ctx.font = "11px 'JetBrains Mono', monospace"; ctx.textBaseline = "middle";
    // labels: nearest first, skipping any that would overlap one already drawn
    const boxes = [[w - 56, 0, w, 130]];  // keep labels out from under the zoom buttons
    boxes.push(...this.hits.map((i) => [this.screen[3 * i] - 10, this.screen[3 * i + 1] - 10, this.screen[3 * i] + 10, this.screen[3 * i + 1] + 10]));
    const marked = new Set(this.marks);
    for (const i of this.marks) {  // reserve the title-match label's space first
      const x = this.screen[3 * i], y = this.screen[3 * i + 1];
      boxes.push([x - 10, y - 10, x + 15 + ctx.measureText(this.meta[i].t).width * 1.15, y + 10]);
    }
    const near = this.labels.slice(0, labelCount(zoom, this.labels.length)).filter((i) => !marked.has(i)).filter((i) => !hit.has(i) && this.screen[3 * i + 2] > -0.3)
      .sort((a, b) => this.screen[3 * b + 2] - this.screen[3 * a + 2]);
    for (const i of near) {
      const x = this.screen[3 * i], y = this.screen[3 * i + 1], tw = ctx.measureText(this.meta[i].t).width;
      const box = [x - 2, y - 7, x + 6 + tw, y + 7];
      if (box[0] < 0 || box[1] < 0 || box[3] > h || box[2] > w || boxes.some((b) => box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1])) continue;
      boxes.push(box);
      ctx.fillStyle = "rgba(107,101,90,.95)"; ctx.fillText(this.meta[i].t, x + 5, y);
      ctx.fillRect(x - 1.5, y - 1.5, 3, 3);
    }
    this.hits.forEach((i, k) => {
      const x = this.screen[3 * i], y = this.screen[3 * i + 1];
      ctx.beginPath(); ctx.arc(x, y, 8, 0, 2 * Math.PI);
      ctx.fillStyle = "#c8402a"; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = "#f4efe4"; ctx.stroke();
      ctx.fillStyle = "#fff8f0"; ctx.font = "600 10px 'JetBrains Mono', monospace"; ctx.textAlign = "center";
      ctx.fillText(String(k + 1), x, y + 0.5); ctx.textAlign = "left";
    });
    for (const i of this.marks) {  // exact title matches: ink ring and name, always shown
      const x = this.screen[3 * i], y = this.screen[3 * i + 1];
      ctx.beginPath(); ctx.arc(x, y, 9, 0, 2 * Math.PI); ctx.lineWidth = 2.5; ctx.strokeStyle = "#1d1b17"; ctx.stroke();
      ctx.font = "600 12px 'JetBrains Mono', monospace"; ctx.fillStyle = "#1d1b17"; ctx.fillText(this.meta[i].t, x + 13, y);
    }
    if (this.hover >= 0) {
      const x = this.screen[3 * this.hover], y = this.screen[3 * this.hover + 1];
      ctx.beginPath(); ctx.arc(x, y, 6, 0, 2 * Math.PI); ctx.lineWidth = 2; ctx.strokeStyle = "#1d1b17"; ctx.stroke();
    }
  }
}
