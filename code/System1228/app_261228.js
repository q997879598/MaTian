"use strict";
const $ = (id) => document.getElementById(id);
const shapes = {
  grid: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  library: "M3 4h18v16H3zM3 17l6-6 5 5 3-3 4 4M16 8a1.3 1.3 0 1 0 0 .1",
  chart: "M3 3v18h18M8 16v-4m5 4V6m5 10V9",
  help: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4 2.85q-1 .5-1 2.15M12 17v.1",
  settings:
    "M3 6h5m4 0h9M3 12h11m4 0h3M3 18h4m4 0h10M12 6a2 2 0 1 1-4 0 2 2 0 1 1 4 0M18 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0M11 18a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
  left: "M15 6l-6 6 6 6",
  right: "M9 6l6 6-6 6",
  down: "M6 9l6 6 6-6",
  upload: "M12 16V3M6 9l6-6 6 6M3 15v5h18v-5",
  download: "M12 3v13M6 10l6 6 6-6M3 15v5h18v-5",
  camera: "M4 6h4l2-3h4l2 3h4q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V8q0-2 2-2M16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
  radar: "M21 9a9.5 9.5 0 1 1-6-6M17 11a5 5 0 1 1-4-4M12 12l8-9M13 12a1 1 0 1 1-2 0 1 1 0 1 1 2 0",
  fit: "M3 8V3h5m8 0h5v5M3 16v5h5m8 0h5v-5M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
  expand: "M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5",
  plus: "M4 12h16M12 4v16",
  minus: "M4 12h16",
  x: "M6 6l12 12M6 18 18 6",
  eye: "M2 12Q12-4 22 12 12 28 2 12M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
  alert: "M10.3 4a2 2 0 0 1 3.4 0l8.2 14a2 2 0 0 1-1.7 3H3.8a2 2 0 0 1-1.7-3ZM12 9v5m0 3v.1",
  target:
    "M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0M12 1v5m0 12v5M1 12h5m12 0h5M14 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
};
const icon = (n) => '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="' + shapes[n] + '"/></svg>';
document.querySelectorAll("i[data-i]").forEach((i) => (i.innerHTML = icon(i.dataset.i)));
const clean = (s) => String(s).replace(/[&<>"']/g, (k) => "&#" + k.charCodeAt(0) + ";");
const tag = (p) => (p.boundary ? p.id : "T" + p.id);
const pad = (n) => String(n).padStart(2, "0"),
  fmt = (n, p = 1) => (Number.isFinite(n) ? n.toFixed(p) : "—");
const colors = ["#51ddca", "#ffbc57", "#ff7773", "#afc5dc"],
  levels = ["关注", "警戒", "高危", "待核"];
const names = ["障碍物", "水面", "天空"],
  palette = [
    [247, 195, 37],
    [41, 167, 224],
    [90, 75, 164],
  ];
const initial = {
  height: 4,
  fov: 70,
  roll: 0,
  err: 2,
  speed: 6,
  heading: 0,
  buffer: 15,
  gap: 15,
  red: 8,
  yellow: 20,
  source: "示例参数",
};
const state = new Map(),
  version = "261228";
let pos = 2,
  scene,
  st,
  w,
  h,
  images = [],
  layer = 1,
  showPins = true,
  points = [],
  focus = null,
  adding = false,
  busy = false,
  drawView,
  toastTimer,
  service = false;
const rangeSteps = [
  10, 20, 40, 60, 80, 100, 120, 160, 200, 300, 400, 600, 800, 1000, 1600, 2000, 3000, 5000, 8000, 10000,
];
let scale = 160;
function note(s) {
  clearTimeout(toastTimer);
  $("toast").textContent = s;
  $("toast").hidden = false;
  toastTimer = setTimeout(() => ($("toast").hidden = true), 3500);
}
function modal(title, html, wide = false) {
  $("modal").className = wide ? "wide" : "";
  $("modalTitle").textContent = title;
  $("body").innerHTML = html + '<div class="error" id="error" role="alert"></div>';
  if (!$("modal").open) $("modal").showModal();
  $("modal").scrollTop = 0;
}
function closeModal() {
  $("modal").close();
}
$("close").onclick = closeModal;
$("modal").onclick = (e) => {
  if (e.target === $("modal") && e.clientX < $("modal").getBoundingClientRect().left) closeModal();
};
function loadImage(src) {
  return new Promise((res, rej) => {
    let a = new Image();
    a.onload = () => res(a);
    a.onerror = () => rej(Error("无法解码图像"));
    a.src = src;
  });
}
function canvas(a, b) {
  const f = document.createElement("canvas");
  f.width = a;
  f.height = b;
  return f;
}
function readMask(mask) {
  let f = canvas(mask.width, mask.height),
    ctx = f.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(mask, 0, 0);
  const rgba = ctx.getImageData(0, 0, f.width, f.height).data,
    m = new Uint8Array(f.width * f.height);
  for (let i = 0, j = 0; i < m.length; i++, j += 4) {
    if (rgba[j + 3] !== 255 || rgba[j] !== rgba[j + 1] || rgba[j] !== rgba[j + 2] || rgba[j] > 2)
      throw Error("请使用单通道标签 PNG，仅含 0、1、2。彩色预览图无法作为掩膜。");
    m[i] = rgba[j];
  }
  f.width = 0;
  return m;
}
function renderImages(photo, m, W, H) {
  const s = Math.min(1, 1680 / photo.width, 1400 / photo.height),
    a = Math.round(photo.width * s),
    b = Math.round(photo.height * s);
  const original = canvas(a, b),
    overlay = canvas(a, b),
    mask = canvas(a, b);
  const ctx = original.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(photo, 0, 0, a, b);
  const o = ctx.getImageData(0, 0, a, b),
    k = ctx.createImageData(a, b),
    d = o.data,
    t = k.data;
  // Mirror the project's luminance-preserving 28% tint, at display resolution.
  for (let y = 0; y < b; y++)
    for (let x = 0; x < a; x++) {
      const j = (y * a + x) * 4,
        i = Math.floor(((y + 0.5) * H) / b) * W + Math.floor(((x + 0.5) * W) / a),
        l = m[i],
        col = palette[l];
      const edge = (x && t[j - 4] !== col[0]) || (y && t[j - 4 * a] !== col[0]),
        alpha = edge ? 0.56 : 0.28;
      const dl =
        ((d[j] - col[0]) * 0.299 + (d[j + 1] - col[1]) * 0.587 + (d[j + 2] - col[2]) * 0.114) *
        (edge ? 0.35 : 0.85);
      for (let c = 0; c < 3; c++) {
        d[j + c] += (col[c] + dl - d[j + c]) * alpha;
        t[j + c] = col[c];
      }
      t[j + 3] = 255;
    }
  overlay.getContext("2d").putImageData(o, 0, 0);
  mask.getContext("2d").putImageData(k, 0, 0);
  return [original, overlay, mask];
}
function fresh(info, cfg) {
  return {
    info,
    c: { ...initial, horizon: scene.horizon ?? info.horizon, ...cfg },
    raw: info.points.map((p, i, arr) => ({
      ...p,
      id: p.boundary ? "B" + pad(i - arr.findIndex((q) => q.boundary) + 1) : pad(i + 1),
    })),
    motions: {},
    next: info.points.length + 1,
  };
}
async function openScene(idx) {
  if (busy) return;
  busy = true;
  try {
    const s = scenes[(idx + scenes.length) % scenes.length];
    const [img, mask] = await Promise.all([loadImage(s.im), loadImage(s.mask)]);
    const W = mask.width,
      H = mask.height;
    if (W !== s.size[0] || H !== s.size[1] || Math.abs(W / H - img.width / img.height) > 0.01)
      throw Error("原图与掩膜尺寸不符");
    const m = readMask(mask),
      info = state.get(s.key)?.info ?? Geo.extract(m, W, H),
      pics = renderImages(img, m, W, H);
    pos = scenes.indexOf(s);
    scene = s;
    images = pics;
    w = W;
    h = H;
    focus = null;
    adding = false;
    st = state.get(s.key) ?? fresh(info);
    state.set(s.key, st);
    $("index").textContent = pad(pos + 1) + " / " + pad(scenes.length);
    $("name").textContent = s.name;
    $("model").textContent = s.source === "#19580" ? "SegMAN-B  ·  #19580" : s.source;
    $("meta").textContent = W + " × " + H;
    $("legend").innerHTML = info.counts
      .map(
        (n, i) =>
          '<span class="key"><b style="background:rgb(' +
          palette[i] +
          ')"></b>' +
          names[i] +
          " <em>" +
          fmt((n * 100) / (W * H)) +
          "%</em></span>",
      )
      .join("");
    refresh(true);
  } finally {
    busy = false;
  }
}
function direction(p) {
  return !p?.loc
    ? "方位待核"
    : Math.abs(p.loc.bearing) < 2
      ? "正前方"
      : (p.loc.bearing < 0 ? "左舷 " : "右舷 ") + fmt(Math.abs(p.loc.bearing)) + "°";
}
function dist(p) {
  return p.loc ? fmt(p.loc.d) + " m" : "—";
}
function risk(p) {
  return p.loc ? levels[p.level] : levels[3];
}
function autoRange() {
  const f = Geo.fence(st.c),
    max = Math.max(f.watch * 1.12, ...points.filter((p) => p.loc).map((p) => p.loc.d * 1.25));
  scale = rangeSteps.find((x) => x >= max) ?? 10000;
}
function refresh(fit = false) {
  const c = st.c;
  points = st.raw
    .filter((p) => !p.hide)
    .map((p) => {
      const loc = Geo.project(p, w, h, c),
        m = st.motions[p.id];
      if (!loc) return { ...p, level: 3, loc: null };
      const vel = Geo.velocity(loc, c, m, w, h);
      return { ...p, loc, ...Geo.assess(loc, c, vel), motion: m };
    });
  const sorted = points
    .slice()
    .sort(
      (a, b) =>
        (b.loc ? b.level : -1) - (a.loc ? a.level : -1) || (a.loc?.d ?? Infinity) - (b.loc?.d ?? Infinity),
    );
  const lead = sorted[0];
  if (!points.some((p) => p.id === focus)) focus = lead?.id;
  if (fit) autoRange();
  $("calibrate").textContent = c.source;
  $("count").textContent = points.length;
  $("summary").textContent =
    "本船 " + fmt(c.speed) + " kn   ·   航向 " + fmt(c.heading, 0) + "°   ·   " + c.source;
  $("clearPoints").hidden = !st.raw.some((p) => p.hide || p.manual);
  $("targets").innerHTML =
    sorted
      .map(
        (p) =>
          '<tr data-id="' +
          p.id +
          '" class="' +
          (focus === p.id ? "chosen" : "") +
          '"><td><button style="color:' +
          colors[p.level] +
          '">' +
          tag(p) +
          (p.boundary ? " · 边界" : "") +
          (p.manual ? " · 手动" : p.motion?.demo ? " · 模拟" : p.motion ? " · 输入" : "") +
          "</button></td><td>" +
          direction(p) +
          "</td><td>" +
          dist(p) +
          "</td><td>" +
          (p.loc ? fmt(p.loc.lo) + " – " + fmt(p.loc.hi) + " m" : "地平线附近") +
          "</td><td>" +
          (p.dcpa != null ? fmt(p.dcpa) + " m" : "—") +
          "</td><td>" +
          (p.tcpa != null ? (p.tcpa < 0 ? "已过 " : "") + fmt(Math.abs(p.tcpa)) + " s" : "—") +
          '</td><td style="color:' +
          colors[p.level] +
          '">' +
          risk(p) +
          '</td><td><button data-detail="' +
          p.id +
          '" class="textBtn">' +
          (p.boundary ? "边界详情" : "详情与运动") +
          "</button></td></tr>",
      )
      .join("") || '<tr><td colspan="8">没有可用的独立接触点。请查看分割图，必要时手动加点。</td></tr>';
  const info = st.info,
    invalid = points.filter((p) => !p.loc).length;
  $("quality").textContent =
    "水线扰动 ±" +
    c.err +
    " px，仅反映像素敏感性。" +
    (info.edges
      ? "触边或大范围区域 " + info.edges + " 处。B 表示连续水线的代表点，未成线区域需复核。"
      : "") +
    (info.overflow ? "仅保留面积最大的 40 个候选。" : "") +
    (invalid ? invalid + " 个点无法可靠投影。" : "") +
    (scene.match ? "本图与训练参考场景相似。" : "") +
    " 未提供运动数据的目标不计算 DCPA / TCPA。";
  warning(lead);
  draw();
  radar();
}
function warning(p) {
  const c = st.c,
    f = Geo.fence(c),
    n = $("notice"),
    l = p?.level ?? 3;
  n.style.setProperty("--c", colors[l]);
  let title = "点位待核",
    reason = "无法估距，请检查障碍物水线、地平线及画面边缘。";
  if (p?.loc) {
    title = ["持续观察", "警戒提示", "高危提示"][l] + "　" + tag(p) + " · " + direction(p);
    const basis =
      p.cpa > p.cur
        ? "预计 " + fmt(p.tcpa) + " 秒后最近会遇距离 " + fmt(p.dcpa) + " m"
        : l
          ? "估距 " +
            dist(p) +
            "，位于 " +
            fmt(l === 2 ? f.danger : f.watch, 0) +
            " m " +
            (l === 2 ? "高危" : "警戒") +
            "围栏内"
          : "当前估距在警戒围栏外";
    reason =
      (c.source === "示例参数" ? "示例推演 · " : "") +
      basis +
      "。" +
      (p.boundary
        ? "该处为连续边界，请复核岸线与船体。"
        : p.vel
          ? p.motion.demo
            ? "模拟运动，请勿用于导航。"
            : "按输入运动外推，请核对航迹。"
          : "单帧无法判定相对运动，请复核目标动态。");
  }
  const metric = (t, v, u) =>
    "<div><span>" +
    t +
    "</span><b>" +
    v +
    "</b>" +
    (v !== "—" ? "<small>" + u + "</small>" : "") +
    "</div>";
  n.innerHTML =
    '<div class="signal"><i data-i="alert">' +
    icon(l === 0 ? "eye" : "alert") +
    '</i></div><div class="explain"><h2>' +
    title +
    "</h2><p>" +
    reason +
    '</p></div><div class="metrics">' +
    metric("估计距离", fmt(p?.loc?.d), "m") +
    metric("DCPA", fmt(p?.dcpa), "m") +
    metric("TCPA", fmt(p?.tcpa), "s") +
    '</div><button class="textBtn" id="review">' +
    (p ? "查看 " + tag(p) : "检查参数") +
    '<i data-i="right">' +
    icon("right") +
    "</i></button>";
  $("review").onclick = () => (p ? details(p) : settings());
}
let printing = false;
function draw() {
  if (!scene) return;
  const frame = $("frame"),
    f = $("photo"),
    a = printing ? 612 : frame.clientWidth,
    b = printing ? 284 : frame.clientHeight;
  if (!a || !b) return;
  const full = !printing && $("vision").classList.contains("large");
  const fit = Math.min(a / w, b / h),
    cover = Math.max(a / w, b / h);
  // Focus the horizon on the overview only if all candidate boxes stay visible.
  const crop =
    !full &&
    cover === a / w &&
    cover * h <= b * 1.7 &&
    points.length &&
    points.every((p) => {
      const y = p.box?.[1] ?? p.v,
        end = p.box ? y + p.box[3] : p.v;
      return (y - h / 2) * cover + b / 2 > 46 && (end - h / 2) * cover + b / 2 < b - 10;
    });
  const s = crop ? cover : fit,
    x = (a - w * s) / 2,
    y = (b - h * s) / 2;
  drawView = { s, x, y };
  const dpr = Math.min(2, devicePixelRatio || 1);
  f.width = a * dpr;
  f.height = b * dpr;
  const ctx = f.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.drawImage(images[layer], x, y, w * s, h * s);
  $("meta").textContent = w + " × " + h + (crop ? "  ·  局部" : "");
  $("pins").className = adding ? "pick" : "";
  $("hint").hidden = !adding;
  $("hint").textContent = "点击目标与水面的接触点，再次点加点可取消";
  $("mark").classList.toggle("selected", adding);
  if (showPins)
    for (const p of points.filter((t) => t.boundary)) {
      let prev = null;
      ctx.beginPath();
      for (const [u, v] of p.path) {
        const X = x + (u + 0.5) * s,
          Y = y + (v + 0.5) * s;
        if (prev && u - prev.u < w * 0.025 && Math.abs(prev.v - v) < h * 0.04) ctx.lineTo(X, Y);
        else ctx.moveTo(X, Y);
        prev = { u, v };
      }
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#e4f1f9";
      ctx.stroke();
    }
  if (adding) {
    const Y = y + (h * s * st.c.horizon) / 100,
      dy = ((w * s) / 2) * Math.tan(st.c.roll * Geo.rad);
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 5]);
    ctx.beginPath();
    ctx.moveTo(x, Y - dy);
    ctx.lineTo(a - x, Y + dy);
    ctx.stroke();
  }
  $("pins").innerHTML = "";
  if (!showPins || adding) return;
  const used = [];
  for (const p of points) {
    const X = x + (p.u + 0.5) * s,
      Y = y + (p.v + 0.5) * s;
    let dy = Math.max(58, p.box ? (p.v - p.box[1]) * s + 47 : 68);
    while (used.some(([l, t]) => Math.abs(l - X) < 54 && Math.abs(t - (Y - dy)) < 32) && dy < Y - 36)
      dy += 34;
    dy = Math.min(dy, Math.max(29, Y - 3));
    used.push([X, Y - dy]);
    const b = document.createElement("button");
    b.dataset.id = p.id;
    b.className = "pin" + (p.id === focus ? " current" : "");
    b.style.cssText =
      "--c:" +
      colors[p.level] +
      ";--dy:" +
      dy +
      "px;left:" +
      (100 * X) / a +
      "%;top:" +
      (100 * Y) / (printing ? 284 : frame.clientHeight) +
      "%";
    b.innerHTML = "<strong>" + tag(p) + "</strong>";
    b.title = direction(p) + " · " + dist(p) + " · " + risk(p);
    $("pins").append(b);
  }
}
function radar() {
  if (!scene) return;
  const c = st.c,
    f = Geo.fence(c),
    cx = 270,
    cy = 365,
    R = 320,
    unit = R / scale;
  const polar = (deg, r) => [cx + r * Math.sin(deg * Geo.rad), cy - r * Math.cos(deg * Geo.rad)];
  function arc(r, a, b) {
    return "M" + polar(a, r) + " A" + r + " " + r + " 0 0 1 " + polar(b, r);
  }
  const field = c.fov / 2;
  const sector = (r) => arc(r, -field, field) + " L270 365 Z";
  const label = (x, y, t, color = "#99b8cb", extra = "") =>
    '<text x="' +
    x +
    '" y="' +
    y +
    '" text-anchor="middle" fill="' +
    color +
    '" ' +
    extra +
    ">" +
    t +
    "</text>";
  const line = (a, b, s, extra = "") =>
    '<path d="M' + a + " L" + b + '" stroke="' + s + '" ' + extra + "/>";
  let g =
    '<defs><radialGradient id="sea" cx=".5" cy="1" r="1"><stop stop-color="#40dec7" stop-opacity=".18"/><stop offset="1" stop-color="#40dec7" stop-opacity=".035"/></radialGradient></defs>';
  g +=
    '<path d="' +
    sector(R) +
    '" fill="url(#sea)" stroke="#42c9bb" stroke-width="1.25" stroke-opacity=".68"/>';
  for (const [r, k] of [
    [f.watch, 1],
    [f.danger, 2],
  ]) {
    g += '<path d="' + sector(Math.min(R, r * unit)) + '" fill="' + colors[k] + '" fill-opacity=".09"/>';
    if (r * unit < R)
      g +=
        '<path d="' +
        arc(r * unit, -field, field) +
        '" fill="none" stroke="' +
        colors[k] +
        '" stroke-width="1.5" stroke-dasharray="6 4" opacity=".95"/>';
  }
  for (let a = -90; a <= 90; a += 15)
    g += line(
      [cx, cy],
      polar(a, R),
      a === 0 ? "#74caca" : "#406277",
      'stroke-dasharray="4 5" opacity=".68"',
    );
  for (let i = 1; i <= 4; i++) {
    const r = (i * R) / 4;
    g +=
      '<circle cx="270" cy="365" r="' +
      r +
      '" stroke="' +
      (i === 4 ? "#3f7085" : "#2f5366") +
      '" stroke-width="1.1" fill="none"/>';
    g += label(
      ...polar(-43, r),
      fmt((scale * i) / 4, scale === 10 ? 1 : 0) + " m",
      "#98b8cc",
      'stroke="#0c1e2b" stroke-width="4" paint-order="stroke"',
    );
  }
  for (let a = -90; a <= 90; a += 2)
    g += line(polar(a, R), polar(a, R + (a % 10 === 0 ? 9 : 4)), "#456f82");
  for (let a = -30; a <= 30; a += 15)
    g += label(
      ...polar(a, R + 22),
      (a > 0 ? "+" : a < 0 ? "−" : "") + Math.abs(a) + "°",
      a === 0 ? "#8eece1" : "#83a8bd",
    );
  g += label(55, 351, "左舷") + label(485, 351, "右舷");
  g += "<!--origin-->";
  let off = 0,
    used = [];
  for (const p of points) {
    if (p.boundary) {
      let prev = null,
        d = "";
      for (const [u, v] of p.path) {
        const z = Geo.project({ u, v }, w, h, c);
        if (!z || z.d > scale) {
          prev = null;
          continue;
        }
        const x = cx + unit * z.x,
          y = cy - unit * z.y;
        const join = prev && u - prev.u < w * 0.025 && Math.hypot(x - prev.x, y - prev.y) < 35;
        d += (join ? " L" : " M") + x + " " + y;
        prev = { u, x, y };
      }
      g +=
        '<path d="' +
        d +
        '" stroke="#adc5de" opacity=".88" stroke-width="3" fill="none" stroke-linecap="round"/>';
    }
    const q = p.loc;
    if (!q) continue;
    const X = cx + unit * q.x,
      Y = cy - unit * q.y;
    if (q.d > scale || X < 10 || X > 530) {
      off++;
      continue;
    }
    let k = colors[p.level],
      sel = p.id === focus;
    const a = p.loc.bearing;
    if (sel) g += line([cx, cy], [X, Y], k, 'stroke-dasharray="4 4"');
    if (p.vel && p.tcpa > 0) {
      const t = Math.min(c.yellow, p.tcpa);
      g += line(
        [X, Y],
        [X + unit * t * p.vel[0], Y - unit * t * p.vel[1]],
        k,
        'stroke-width="2" stroke-dasharray="2 3"',
      );
    }
    g += line(
      polar(a, unit * q.lo),
      polar(a, unit * Math.min(q.hi, scale)),
      k,
      'opacity=".45" stroke-width="3"',
    );
    let dx = (a < -2 ? -1 : 1) * 30,
      dy = a < -2 ? -20 : Math.abs(a) < 4 ? 16 : -19;
    if (X + dx < 20 || X + dx > 520) dx *= -1;
    while (used.some(([x, y]) => Math.abs(x - X - dx) < 41 && Math.abs(y - Y - dy) < 25) && Y + dy > 44)
      dy -= 26;
    used.push([X + dx, Y + dy]);
    g +=
      '<g data-id="' +
      p.id +
      '" role="button" tabindex="0" aria-label="' +
      tag(p) +
      " " +
      dist(p) +
      '" transform="translate(' +
      X +
      " " +
      Y +
      ')"><title>' +
      tag(p) +
      " · " +
      direction(p) +
      " · " +
      dist(p) +
      "</title>";
    if (sel)
      g +=
        '<circle r="19" fill="' +
        k +
        '" opacity=".11"/><circle r="13" fill="none" stroke="' +
        k +
        '" opacity=".85"/>';
    g +=
      '<circle r="7" fill="' +
      k +
      '" stroke="#0b1e29" stroke-width="2"/><circle r="13" fill="transparent"/>';
    g += line([dx * 0.27, dy * 0.27], [dx * 0.68, dy * 0.68], k, 'opacity=".8"');
    g +=
      label(
        dx,
        dy + 4,
        tag(p),
        k,
        'font-size="15" font-weight="700" stroke="#0b1924" stroke-width="4" paint-order="stroke"',
      ) + "</g>";
  }
  const boat =
    '<circle cx="270" cy="365" r="24" fill="#153444" stroke="#488999"/><path d="M270 345 281 381 270 375 259 381Z" fill="#73f4dd" stroke="#bafff2"/><path d="M270 345v30l11 6z" fill="#24adaf"/>';
  g = g.replace("<!--origin-->", boat);
  g += label(270, 411, "本船  ·  " + fmt(c.heading, 0) + "°", "#b1d3df", 'font-size="14"');
  $("radar").innerHTML = g;
  $("range").textContent = "量程 " + scale + " m" + (off ? " · " + off + " 个超界" : "");
  $("zones").innerHTML = [
    [2, "高危 ≤ " + fmt(f.danger, 0) + " m"],
    [1, "警戒 ≤ " + fmt(f.watch, 0) + " m"],
    [0, "外围关注"],
  ]
    .map(([k, t]) => '<span class="key"><b style="background:' + colors[k] + '"></b>' + t + "</span>")
    .join("");
}
const field = (id, title, v, min, max, step = "any") =>
  "<label>" +
  title +
  '<input required type="number" id="v_' +
  id +
  '" min="' +
  min +
  '" max="' +
  max +
  '" step="' +
  step +
  '" value="' +
  v +
  '"></label>';
const value = (id) => Number($("v_" + id).value);
const btn = (id, label, primary = false) =>
  '<button type="button" id="' +
  id +
  '" class="btn ' +
  (primary ? "primary" : "") +
  '">' +
  label +
  "</button>";
const saveBtn = (t) => '<button type="submit" class="btn primary">' + t + "</button>";
function settings() {
  const c = st.c;
  const fields = [
    ["height", "相机离水高度 / m", 0.1, 100],
    ["fov", "水平视场角 / °", 10, 120],
    ["horizon", "中心地平线位置 / 图高 %", 1, 97],
    ["roll", "地平线右倾 / °", -30, 30],
    ["err", "水线扰动 / px", 1, 40, 1],
    ["heading", "本船真航向 / °", 0, 359.99],
    ["speed", "本船航速 / kn", 0, 65],
    ["buffer", "高危基础半径 / m", 1, 1500],
    ["gap", "警戒额外余量 / m", 1, 1500],
    ["red", "高危时间 / s", 1, 300],
    ["yellow", "警戒时间 / s", 2, 900],
  ];
  modal(
    "投影与电子围栏",
    '<form id="param"><p class="note">仅应用于当前图像。相机光轴须朝向船首，假定水平水面、中心主点、方形像素和已去畸变。示例参数不代表拍摄设备的实际标定值。</p><canvas id="preview" style="width:100%;height:144px;background:#09111b;cursor:crosshair"></canvas><p class="note">点击预览设置穿过该点的地平线。虚线为当前参考线，岸线不一定是地平线。</p><div class="form">' +
      fields.map((a) => field(a[0], a[1], c[a[0]], ...a.slice(2))).join("") +
      '<label>参数来源<select id="src"><option>示例参数</option><option>手动估计</option><option>标定输入</option></select></label></div><p id="formula"></p><div class="row">' +
      btn("reset", "还原示例") +
      saveBtn("应用并重算") +
      "</div></form>",
  );
  $("src").value = c.source;
  const v = $("preview");
  v.width = 940;
  v.height = 288;
  const z = Math.min(v.width / w, v.height / h),
    l = (v.width - w * z) / 2,
    t = (v.height - h * z) / 2;
  function show() {
    const ctx = v.getContext("2d");
    ctx.clearRect(0, 0, 940, 288);
    ctx.drawImage(images[0], l, t, w * z, h * z);
    const y = t + (h * z * value("horizon")) / 100,
      dy = ((w * z) / 2) * Math.tan(Geo.rad * value("roll"));
    ctx.beginPath();
    ctx.moveTo(l, y - dy);
    ctx.lineTo(940 - l, y + dy);
    ctx.lineWidth = 3;
    ctx.setLineDash([12, 7]);
    ctx.strokeStyle = "#ff7759";
    ctx.stroke();
    const f = Geo.fence(Object.fromEntries(fields.map(([k]) => [k, value(k)])));
    $("formula").textContent = "当前高危半径 " + fmt(f.danger) + " m，警戒半径 " + fmt(f.watch) + " m。";
  }
  v.onclick = (e) => {
    const b = v.getBoundingClientRect(),
      x = ((e.clientX - b.left) * 940) / b.width,
      y = ((e.clientY - b.top) * 288) / b.height;
    if (x < l || x > 940 - l) return;
    $("v_horizon").value = fmt(
      Geo.clamp(((y - t - (x - 470) * Math.tan(Geo.rad * value("roll"))) * 100) / (h * z), 1, 97),
      2,
    );
    $("src").value = "手动估计";
    show();
  };
  $("param").oninput = (e) => {
    if (e.target !== $("src") && $("src").value === "示例参数") $("src").value = "手动估计";
    show();
  };
  show();
  $("reset").onclick = () => {
    st.c = { ...initial, horizon: scene.horizon ?? st.info.horizon };
    settings();
    refresh(true);
  };
  $("param").onsubmit = (e) => {
    e.preventDefault();
    if (value("yellow") <= value("red")) return ($("error").textContent = "警戒时间必须大于高危时间。");
    st.c = { ...Object.fromEntries(fields.map(([k]) => [k, value(k)])), source: $("src").value };
    closeModal();
    refresh(true);
  };
}
function details(p) {
  focus = p.id;
  refresh();
  const m = st.motions[p.id] || {},
    c = st.c;
  if (p.boundary) {
    modal(
      "连续水线 " + tag(p) + " · " + dist(p),
      '<p>浅色线表示与画面边缘相连或覆盖大面积的障碍物水线，可能包含岸线、码头或相连船体。代表点采用接近下缘的分位点，无法判断目标类别和运动。此处只进行距离提示。</p><div class="row">' +
        btn("exclude", "排除此段") +
        btn("truth", "记录真值") +
        btn("ok", "知道了", true) +
        "</div>",
    );
    $("exclude").onclick = () => {
      st.raw.find((a) => a.id === p.id).hide = true;
      closeModal();
      refresh(true);
    };
    $("truth").onclick = () => groundTruth(p);
    $("ok").onclick = closeModal;
    return;
  }
  const t = p.tcpa;
  const info = !p.loc
    ? "水线靠近或高于地平线、超出投影范围。请复核点位。"
    : !p.vel
      ? m.mode
        ? "前一帧坐标无法可靠投影。"
        : "缺少相对运动，当前按距离围栏提示。"
      : t == null
        ? "相对速度接近零，最近会遇时刻不唯一。"
        : (t <= 0 ? "最近会遇已到或已过，不触发未来会遇预警。" : "相对运动按匀速直线外推。") +
          (m.demo ? " 模拟运动。" : "") +
          " DCPA " +
          fmt(p.dcpa) +
          " m，TCPA " +
          fmt(t) +
          " s。";
  modal(
    (p.boundary ? "连续边界 " : "目标 ") + tag(p) + "　" + direction(p) + "　" + dist(p),
    "<p>接触点（" +
      p.u +
      ", " +
      p.v +
      "） · " +
      (p.manual ? "手动标记" : "障碍物水线") +
      " · " +
      c.source +
      "</p><p>" +
      info +
      '</p><form id="motion"><label>目标运动来源<select id="motionType"><option value="">仅单帧 · 不假定目标静止</option><option value="vector">手动输入目标真航向和航速</option><option value="pair">同一目标前一帧水线坐标</option></select></label><div id="motionItems"></div><button type="button" id="example" class="textBtn">填入模拟对向航行参数</button><p class="note">输入仅用于研究推演。近似恒速、姿态及本船航向不变，未补偿海浪或滚转变化。不得将无关照片当作连续帧。</p><div class="row">' +
      btn("exclude", "排除此点") +
      btn("truth", "记录真值") +
      saveBtn("应用运动") +
      "</div></form>",
  );
  function controls() {
    const s = $("motionType").value;
    $("motionItems").innerHTML =
      '<p></p><div class="form">' +
      (s === "vector"
        ? field("ts", "目标航速 / kn", m.speed ?? "", 0, 100) +
          field("tc", "目标真航向 / °", m.course ?? "", 0, 359.99)
        : s === "pair"
          ? field("u", "前一帧横坐标 / px", m.u ?? "", 0, w - 1, 1) +
            field("v", "前一帧纵坐标 / px", m.v ?? "", 0, h - 1, 1) +
            field("dt", "帧间隔 / s", m.dt ?? "", 0.1, 600)
          : "") +
      "</div>";
  }
  let demo = !!m.demo;
  $("example").onclick = () => {
    $("motionType").value = "vector";
    controls();
    $("v_ts").value = 10;
    $("v_tc").value = (c.heading + 180) % 360;
    demo = true;
    $("example").textContent = "已填入模拟值，点击应用运动";
  };
  $("motion").oninput = () => {
    demo = false;
    $("example").textContent = "填入模拟对向航行参数";
  };
  $("motionType").value = m.mode || "";
  $("motionType").onchange = controls;
  controls();
  $("exclude").onclick = () => {
    st.raw.find((a) => a.id === p.id).hide = true;
    closeModal();
    refresh(true);
  };
  $("truth").onclick = () => groundTruth(p);
  $("motion").onsubmit = (e) => {
    e.preventDefault();
    const mode = $("motionType").value;
    if (!mode) delete st.motions[p.id];
    else
      st.motions[p.id] =
        mode === "vector"
          ? { mode, demo, course: value("tc"), speed: value("ts") }
          : { mode, u: value("u"), v: value("v"), dt: value("dt") };
    closeModal();
    refresh();
    details(points.find((q) => q.id === p.id));
  };
}
let logs = [];
try {
  logs = JSON.parse(localStorage.getItem("sys1228.logs") || "[]");
  if (!Array.isArray(logs)) logs = [];
} catch {
  logs = [];
}
function persist() {
  try {
    localStorage.setItem("sys1228.logs", JSON.stringify(logs));
  } catch {
    note("此浏览器无法持久保存，请导出评估记录");
  }
}
function groundTruth(p) {
  if (!p.loc) {
    $("error").textContent = "当前点无法投影，不能作为测距样本。";
    return;
  }
  modal(
    "记录独立参考值 · " + tag(p),
    "<p>估距 " +
      dist(p) +
      "，" +
      risk(p) +
      '。请仅录入独立测量数据。样例照片未提供距离和风险真值。</p><form id="record"><div class="form">' +
      field("truth", "参考距离 / m", "", 0.01, 100000) +
      '<label>人工风险标注<select id="truthLevel"><option value="">未标注</option>' +
      levels
        .slice(0, 3)
        .map((v, i) => '<option value="' + i + '">' + v + "</option>")
        .join("") +
      '</select></label></div><label>真值来源<input id="remark" required maxlength="100" placeholder="例如 同步测距记录编号"></label><div class="row">' +
      saveBtn("保存记录") +
      "</div></form>",
  );
  $("record").onsubmit = (e) => {
    e.preventDefault();
    if (!$("remark").value.trim()) return;
    const item = {
      file: scene.file,
      id: tag(p),
      u: p.u,
      v: p.v,
      estimated: p.loc.d,
      truth: value("truth"),
      level: p.level,
      label: $("truthLevel").value,
      source: $("remark").value,
      cfg: st.c,
      motion: st.motions[p.id] || null,
    };
    logs.push(item);
    persist();
    records();
  };
}
function records() {
  const n = logs.length,
    tag = logs.filter((r) => r.label !== ""),
    e = logs.map((r) => r.estimated - r.truth);
  const avg = (f) => (n ? e.reduce((s, x) => s + f(x), 0) / n : null);
  modal(
    "测距与预警评估",
    "<p>已记录 " +
      n +
      " 次测量　 MAE " +
      fmt(avg(Math.abs), 2) +
      " m　 RMSE " +
      (n ? fmt(Math.sqrt(avg((x) => x * x)), 2) : "—") +
      " m　 三级预警准确率 " +
      (tag.length ? fmt((100 * tag.filter((r) => r.level === +r.label).length) / tag.length) + "%" : "—") +
      " （有标注 " +
      tag.length +
      ' 次）</p><p class="note">在目标详情中录入独立参考值。结果按记录逐条统计，保存在此浏览器中。不同配置、重复样本会影响评估，请按实验分组导出。</p><div class="scroll"><table><thead><tr><th>文件 / 目标</th><th>估距 / 真值 (m)</th><th>预测 / 标注</th><th>来源</th><th></th></tr></thead><tbody>' +
      logs
        .map(
          (r, i) =>
            "<tr><td>" +
            clean(r.file) +
            " · " +
            clean(r.id) +
            "</td><td>" +
            fmt(r.estimated) +
            " / " +
            fmt(r.truth) +
            "</td><td>" +
            clean(levels[r.level]) +
            " / " +
            clean(levels[r.label] || "—") +
            "</td><td>" +
            clean(r.source) +
            '</td><td><button data-delete="' +
            i +
            '">移除</button></td></tr>',
        )
        .join("") +
      '</tbody></table></div><div class="row">' +
      btn("logExport", "导出评估 JSON", true) +
      "</div>",
    true,
  );
  $("body")
    .querySelectorAll("[data-delete]")
    .forEach(
      (b) =>
        (b.onclick = () => {
          if (confirm("移除此条参考记录？")) {
            logs.splice(+b.dataset.delete, 1);
            persist();
            records();
          }
        }),
    );
  $("logExport").onclick = () => saveJSON(logs, "评估记录_261228.json");
}
function library() {
  modal(
    "场景库",
    '<p class="note">前 13 张为实景检查照片，另 15 张为与训练参考场景相似的晴雾对照。每张独立分析，不构成连续航迹。</p><div class="gallery">' +
      scenes
        .map(
          (s, i) =>
            '<button data-scene="' +
            i +
            '" class="' +
            (pos === i ? "selected" : "") +
            '"><img loading="lazy" alt="" src="' +
            s.im +
            '"><span>' +
            pad(i + 1) +
            "　" +
            clean(s.name) +
            "</span></button>",
        )
        .join("") +
      "</div>",
    true,
  );
  $("body")
    .querySelectorAll("[data-scene]")
    .forEach(
      (b) =>
        (b.onclick = () => {
          closeModal();
          switchScene(+b.dataset.scene);
        }),
    );
}
function fileURL(f) {
  return new Promise((resolve, reject) => {
    const a = new FileReader();
    a.onload = () => resolve(a.result);
    a.onerror = reject;
    a.readAsDataURL(f);
  });
}
async function importScene() {
  modal(
    "导入影像",
    "<p>" +
      (service
        ? "GPU 推理可用。仅上传照片时使用 #19580 confirmed60。"
        : "当前可回放样例或导入图像与标签对。新图单独推理需要启动有卡服务。") +
      '</p><form id="upload"><label>照片 · JPEG 或 PNG，最大 20 MB<input type="file" required id="photoFile" accept="image/jpeg,image/png"></label><p></p><label>同尺寸标签图 · 灰度 PNG ' +
      (service ? "（可选）" : "（必需）") +
      '<input id="maskFile" type="file" accept="image/png" ' +
      (service ? "" : "required") +
      '></label><p class="note">0 障碍物，1 水面，2 天空。按 EXIF 校正后宽高一致，最多 1600 万像素。标签对在浏览器本地解析。单图推理会发送至当前服务，导入场景仅在本次会话保留。</p><div class="row">' +
      saveBtn("解析并显示") +
      "</div></form>",
  );
  $("upload").onsubmit = async (e) => {
    e.preventDefault();
    const f = $("photoFile").files[0],
      mask = $("maskFile").files[0],
      b = e.target.querySelector("button"),
      error = $("error");
    b.disabled = true;
    b.textContent = "处理中…";
    error.textContent = "";
    try {
      if ([f, mask].some((x) => x?.size > 20 * 1024 ** 2)) throw Error("文件超过 20 MB");
      if (!["image/jpeg", "image/png"].includes(f.type) || (mask && mask.type !== "image/png"))
        throw Error("请选择 JPEG/PNG 照片和 PNG 标签文件。");
      const im = await fileURL(f),
        photo = await loadImage(im),
        size = [photo.width, photo.height];
      if (
        Math.min(...size) < 32 ||
        size[0] * size[1] > 16e6 ||
        Math.max(...size) > 8192 ||
        Math.max(...size) / Math.min(...size) > 5
      )
        throw Error("图像尺寸超出限制");
      let url;
      if (mask) url = await fileURL(mask);
      else {
        if (!service) throw Error("请同时选择标签图");
        const r = await fetch("./predict", {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream", "X-System1228": "1" },
          body: f,
        });
        if (!r.ok) throw Error("推理失败，请检查服务日志及 GPU 状态。");
        url = await fileURL(await r.blob());
      }
      if (!b.isConnected || !$("modal").open) return;
      const s = {
        key: "user" + scenes.length,
        name: f.name,
        file: f.name,
        size,
        source: mask ? "导入标签" : "#19580",
        mask: url,
        im,
      };
      scenes.push(s);
      try {
        await openScene(scenes.length - 1);
        closeModal();
      } catch (err) {
        scenes.pop();
        throw err;
      }
    } catch (err) {
      error.textContent = err.message;
    } finally {
      b.disabled = false;
      b.textContent = "解析并显示";
    }
  };
}
function save(url, file) {
  const link = document.createElement("a");
  link.href = url;
  link.download = file;
  link.click();
}
function saveJSON(data, file) {
  const u = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
  save(u, file);
  setTimeout(() => URL.revokeObjectURL(u), 5000);
}
function download() {
  modal(
    "导出当前场景",
    '<p>可打印为 PDF，或保存当前场景的图像、位置和预警参数。叠加图按显示分辨率输出，标签图保留原尺寸。</p><div class="row">' +
      btn("png", "分割叠加图") +
      btn("raw", "原始标签 PNG") +
      btn("json", "分析 JSON") +
      btn("pdf", "打印 / PDF", true) +
      "</div>",
  );
  const base = "System1228_" + scene.key + "_261228";
  $("png").onclick = () => save(images[1].toDataURL(), base + "_overlay.png");
  $("raw").onclick = () => save(scene.mask, base + "_mask.png");
  $("json").onclick = () =>
    saveJSON(
      {
        version,
        file: scene.file,
        size: scene.size,
        model: scene.source,
        settings: st.c,
        rings: Geo.fence(st.c),
        counts: st.info.counts,
        targets: points,
        excluded: st.raw.filter((p) => p.hide),
        motionInputs: st.motions,
        notice: "单目平面假设，距离为估算。非实船避碰依据。",
      },
      base + ".json",
    );
  $("pdf").onclick = () => {
    closeModal();
    $("vision").classList.remove("large");
    window.print();
  };
}
$("help").onclick = () =>
  modal(
    "雾航感知系统 · 使用说明",
    '<h3>从照片到预警</h3><p>场景库内置 #19580 的单图实测掩膜。叠加保留原图亮度，透明色强度 28%。点选图中编号联动鸟瞰和表格，再点同一编号查看详情。警示条始终指向最高等级目标，同级取最近者。放大可查看全幅照片。</p><h3>先确认几何参数</h3><p>圆弧和扇形仅表示单目相机下的示意投影。默认相机高 4 m，水平视场角 70°，本船 6 kn。地平线是示例值，可在参数设置中调整。连通区域可能合并船与岸，贴边物体需人工复核。表格距离区间仅测试水线上下移动几个像素的影响。</p><h3>理解预警</h3><p>高危半径 = 基础半径 + 航速 × 高危时间。警戒半径另含警戒余量并按较长时间外推。单帧仅报告围栏。输入目标运动后，若未来 TCPA 和 DCPA 同时达到阈值，将按较高等级提示。TCPA 为负表示已过最近点。外围关注和未检出都不保证安全。</p><p class="note">科研验证，未接入 AIS 或雷达，不能代替驾驶员瞭望。快捷键 ← → 切换场景，Esc 退出放大或取消加点。</p>',
  );
function select(id, detail = false) {
  const p = points.find((q) => q.id === id);
  if (!p) return;
  if (detail || focus === id) {
    details(p);
    return;
  }
  focus = id;
  refresh();
}
$("pins").onclick = (e) => {
  if (adding) {
    const b = $("frame").getBoundingClientRect(),
      { x, y, s } = drawView;
    const u = Math.floor((e.clientX - b.left - x) / s),
      v = Math.floor((e.clientY - b.top - y) / s);
    if (u < 0 || v < 0 || u >= w || v >= h) return note("请选择图像内的接触点");
    focus = pad(st.next++);
    st.raw.push({ id: focus, u, v, manual: true });
    adding = false;
    showPins = true;
    $("tags").classList.remove("off");
    refresh(true);
    return;
  }
  const a = e.target.closest("[data-id]");
  if (a) select(a.dataset.id);
};
$("radar").onclick = (e) => {
  const a = e.target.closest("[data-id]");
  if (a) select(a.dataset.id);
};
$("radar").onkeydown = (e) => {
  if (e.key === "Enter") select(e.target.dataset.id, true);
};
$("targets").onclick = (e) => {
  const tr = e.target.closest("[data-id]");
  if (tr) select(tr.dataset.id, !!e.target.closest("[data-detail]"));
};
$("mark").onclick = () => {
  adding = !adding;
  draw();
};
$("clearPoints").onclick = () => {
  if (confirm("清除本图手动点、排除项与运动输入，保留投影参数？")) {
    st = fresh(st.info, st.c);
    state.set(scene.key, st);
    refresh(true);
  }
};
$("tags").onclick = () => {
  showPins = !showPins;
  $("tags").classList.toggle("off", !showPins);
  draw();
};
$("expand").onclick = () => {
  $("vision").classList.toggle("large");
  draw();
};
$("layers").onclick = (e) => {
  const a = e.target.closest("[data-layer]");
  if (a) {
    layer = +a.dataset.layer;
    for (const b of $("layers").children) b.classList.toggle("on", b === a);
    draw();
  }
};
$("fit").onclick = () => {
  autoRange();
  radar();
};
for (const id of ["in", "out"])
  $(id).onclick = () => {
    scale =
      rangeSteps[Geo.clamp(rangeSteps.indexOf(scale) + (id === "in" ? -1 : 1), 0, rangeSteps.length - 1)];
    radar();
  };
const switchScene = (i) => openScene(i).catch((e) => note(e.message));
$("prev").onclick = () => switchScene(pos - 1);
$("next").onclick = () => switchScene(pos + 1);
$("records").onclick = records;
$("home").onclick = () => window.scrollTo({ top: 0, behavior: "smooth" });
$("choose").onclick = $("library").onclick = library;
$("calibrate").onclick = $("config").onclick = settings;
$("import").onclick = importScene;
$("export").onclick = download;
window.addEventListener("keydown", (e) => {
  if ($("modal").open) return;
  if (e.key === "ArrowLeft") switchScene(pos - 1);
  if (e.key === "ArrowRight") switchScene(pos + 1);
  if (e.key === "Escape") {
    adding = false;
    $("vision").classList.remove("large");
    draw();
  }
});
new ResizeObserver(draw).observe($("frame"));
window.addEventListener("beforeprint", () => {
  printing = true;
  draw();
});
window.addEventListener("afterprint", () => {
  printing = false;
  draw();
});
if (/^https?:$/.test(location.protocol) && location.pathname.endsWith("/")) {
  fetch("./status")
    .then((r) => r.json())
    .then((r) => {
      if (r.app === "System1228" && r.gpu) {
        service = true;
        $("mode").textContent = "GPU 可用";
      }
    })
    .catch(() => {});
}
switchScene(pos);
