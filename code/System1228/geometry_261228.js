// x points starboard, y ahead. Pixels are measured after EXIF correction.
const Geo = (() => {
  const rad = Math.PI / 180,
    knot = 1852 / 3600;
  const clamp = (x, l, h) => Math.min(h, Math.max(l, x));
  function extract(m, w, h) {
    if (m.length !== w * h) throw Error("掩膜尺寸错误");
    const counts = [0, 0, 0],
      runs = [],
      top = [],
      water = [],
      parent = [];
    function root(a) {
      while (a !== parent[a]) {
        parent[a] = parent[parent[a]];
        a = parent[a];
      }
      return a;
    }
    let prev = [];
    for (let y = 0; y < h; y++) {
      let cur = [],
        j = 0,
        x = 0;
      while (x < w) {
        const v = m[y * w + x],
          l = x;
        if (v > 2) throw Error("掩膜只能包含灰度值 0、1、2");
        while (x < w && m[y * w + x] === v) x++;
        counts[v] += x - l;
        if (v === 1) {
          for (let u = l; u < x; u++) if (top[u] === undefined) top[u] = y;
          continue;
        }
        if (v !== 0) continue;
        if (parent.length > 300000) throw Error("掩膜过于碎片化，请检查输入");
        const a = parent.length;
        parent.push(a);
        const r = { l, r: x - 1, y, a };
        runs.push(r);
        cur.push(r);
        while (j < prev.length && prev[j].r < l - 1) j++;
        for (let k = j; k < prev.length && prev[k].l <= x; k++) {
          let q = root(prev[k].a),
            p = root(a);
          if (q !== p) parent[Math.max(p, q)] = Math.min(p, q);
        }
      }
      prev = cur;
    }
    const groups = new Map();
    for (const { l, r, y, a } of runs) {
      const key = root(a);
      if (!groups.has(key)) groups.set(key, { l, r, t: y, b: y, n: 0, base: [] });
      const g = groups.get(key);
      g.l = Math.min(g.l, l);
      g.r = Math.max(g.r, r);
      g.b = y;
      g.n += r - l + 1;
      if (y < h - 1) for (let u = l; u <= r; u++) if (m[(y + 1) * w + u] === 1) g.base.push(y * w + u);
    }
    const cand = [],
      boundaries = [];
    // Reject holes inside a foreground structure. Find water with vertical support.
    function supported(i) {
      const y = Math.floor(i / w),
        available = h - y - 1;
      const n = Math.min(available, Math.max(3, Math.ceil(h * (y > h * 0.7 ? 0.11 : 0.055))));
      if (n < 3) return false;
      let total = 0;
      for (let k = 1; k <= n; k++) total += m[i + k * w] === 1;
      return total / n > 0.82;
    }
    function trace(g) {
      if (g.b === h - 1 || g.r - g.l < w * 0.09 || g.base.length < w * 0.07) return;
      const bins = new Map(),
        dx = Math.max(2, Math.ceil(w / 180));
      for (const i of g.base) {
        if (!supported(i)) continue;
        const x = i % w,
          b = Math.floor(x / dx);
        if (!bins.has(b)) bins.set(b, []);
        bins.get(b).push(i);
      }
      const path = [];
      for (let [b, list] of [...bins].sort((a, b) => a[0] - b[0])) {
        if (list.length < dx * 0.33) continue;
        const i = list[Math.floor(list.length / 2)];
        path.push([i % w, Math.floor(i / w)]);
      }
      if (path.length < 10) return;
      const byHeight = path.slice().sort((a, b) => b[1] - a[1]);
      const [u, v] = byHeight[Math.floor(path.length * 0.12)];
      boundaries.push({ u, v, path, area: g.n, boundary: true });
    }
    let edges = 0;
    for (const g of groups.values()) {
      const width = g.r - g.l + 1;
      if (g.n < Math.max(6, w * h * 0.000006) || width < 3 || g.b === g.t) continue;
      if (!g.l || g.r === w - 1 || g.b === h - 1 || g.t === 0 || width > w * 0.75 || g.n > w * h * 0.24) {
        edges++;
        trace(g);
        continue;
      }
      let a = g.base.filter(supported);
      if (a.length < Math.max(2, width * 0.16)) continue;
      // Robust lower contact, anchored on a real boundary pixel near the horizontal centre.
      const q = Math.floor((a.length - 1) * 0.9),
        bottom = Math.floor(a[q] / w),
        cx = (g.l + g.r) / 2;
      let best = Infinity,
        idx;
      for (const i of a) {
        const cost =
          Math.abs((i % w) - cx) / width + (2 * Math.abs(Math.floor(i / w) - bottom)) / (g.b - g.t + 1);
        if (cost < best) {
          best = cost;
          idx = i;
        }
      }
      cand.push({ u: idx % w, v: Math.floor(idx / w), box: [g.l, g.t, width, g.b - g.t + 1], area: g.n });
    }
    top.forEach((y) => {
      if (y > 0) water.push(y);
    });
    water.sort((a, b) => a - b);
    const horizon = water.length
      ? clamp(Math.round((100 * water[Math.floor(water.length * 0.2)]) / h) - 2, 5, 90)
      : 50;
    cand.sort((a, b) => b.area - a.area);
    const points = cand.slice(0, 40).sort((a, b) => a.u - b.u);
    const overflow = cand.length - points.length;
    points.push(...boundaries.sort((a, b) => b.area - a.area).slice(0, 4));
    return { points, counts, horizon, edges, overflow };
  }
  function ray(u, v, w, h, c) {
    const f = w / 2 / Math.tan((c.fov * rad) / 2),
      roll = c.roll * rad;
    const x = (u + 0.5 - w / 2) / f,
      y = (v + 0.5 - h / 2) / f;
    const a = x * Math.cos(roll) + y * Math.sin(roll),
      b = y * Math.cos(roll) - x * Math.sin(roll);
    const pitch = Math.atan(((0.5 - c.horizon / 100) * h * Math.cos(roll)) / f);
    const down = b * Math.cos(pitch) + Math.sin(pitch),
      ahead = Math.cos(pitch) - b * Math.sin(pitch);
    if (down <= 0 || ahead <= 0) return null;
    const X = (c.height * a) / down,
      Y = (c.height * ahead) / down;
    return { x: X, y: Y, d: Math.hypot(X, Y), bearing: Math.atan2(X, Y) / rad };
  }
  function project(p, w, h, c) {
    const at = (v) => ray(p.u, v, w, h, c);
    const loc = at(p.v),
      far = at(p.v - c.err),
      near = at(p.v + c.err);
    if (!loc || !far || !near || far.d > 10000) return null;
    return { ...loc, lo: near.d, hi: far.d };
  }
  function fence(c) {
    return {
      danger: c.buffer + c.speed * knot * c.red,
      watch: c.buffer + c.speed * knot * c.yellow + c.gap,
    };
  }
  function velocity(p, c, m, w, h) {
    if (!m) return null;
    if (m.mode === "vector") {
      const b = (m.course - c.heading) * rad;
      return [m.speed * knot * Math.sin(b), knot * (m.speed * Math.cos(b) - c.speed)];
    }
    if (m.mode === "pair") {
      const pre = project({ u: m.u, v: m.v }, w, h, c);
      if (pre && m.dt > 0) return [(p.x - pre.x) / m.dt, (p.y - pre.y) / m.dt];
    }
    return null;
  }
  function assess(p, c, vel) {
    const { danger, watch } = fence(c);
    let cur = p.d <= danger ? 2 : p.d <= watch ? 1 : 0,
      cpa = 0,
      t = null,
      d = null;
    if (vel) {
      const [vx, vy] = vel,
        ss = vx * vx + vy * vy;
      if (ss > 1e-8) {
        t = -(p.x * vx + p.y * vy) / ss;
        d = Math.hypot(p.x + t * vx, p.y + t * vy);
        if (t > 0) cpa = t <= c.red && d <= c.buffer ? 2 : t <= c.yellow && d <= c.buffer + c.gap ? 1 : 0;
      }
    }
    return { level: Math.max(cur, cpa), cur, cpa, tcpa: t, dcpa: d, vel };
  }
  return { extract, ray, project, fence, velocity, assess, knot, rad, clamp };
})();
if (typeof module !== "undefined") module.exports = Geo;
