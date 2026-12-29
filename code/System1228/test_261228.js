"use strict";
const assert = require("node:assert/strict");
const G = require("./geometry_261228.js");
const c = {
  fov: 90,
  height: 4,
  roll: 0,
  horizon: 50,
  err: 2,
  speed: 6,
  heading: 0,
  red: 8,
  yellow: 20,
  buffer: 15,
  gap: 15,
};
const eq = (x, y) => assert.ok(Math.abs(x - y) < 1e-7, x + " vs " + y);
const p = G.project({ u: 499.5, v: 269.5 }, 1000, 500, c);
eq(p.d, 100);
eq(p.x, 0);
assert.ok(p.lo < p.d && p.d < p.hi);
assert.equal(G.project({ u: 400, v: 250 }, 1000, 500, c), null);
const q = G.project({ u: 599.5, v: 269.5 }, 1000, 500, c);
eq(q.x, 20);
eq(q.y, 100);
const [vx, vy] = G.velocity(p, c, { mode: "pair", dt: 5, u: 499.5, v: 259.5 }, 1000, 500);
eq(vx, 0);
eq(vy, -20);
eq(G.velocity(p, c, { mode: "vector", course: 180, speed: 6 })[1], -12 * G.knot);
eq(G.velocity(p, c, { mode: "vector", course: 90, speed: 6 })[0], 6 * G.knot);
const a = G.assess(p, c, [0, -20]);
eq(a.tcpa, 5);
eq(a.dcpa, 0);
eq(a.level, 2);
eq(G.assess(p, c, [0, 10]).level, 0);
eq(G.assess(p, c, [0, -8]).level, 1);
eq(G.assess(q, c, [0, -20]).dcpa, 20);
eq(G.assess(q, c, [0, -20]).level, 1);
assert.equal(G.assess(p, c, null).tcpa, null);
assert.equal(G.assess(p, c, [0, 0]).dcpa, null);
const m = new Uint8Array(40 * 30).fill(1);
m.fill(2, 0, 400);
m.fill(0, 500, 505);
m.fill(0, 540, 545);
m.fill(0, 560, 566);
m.fill(0, 600, 606);
const info = G.extract(m, 40, 30);
eq(info.points.length, 1);
eq(info.points[0].u, 22);
eq(info.points[0].v, 13);
eq(info.edges, 1);
eq(info.counts[0], 22);
console.log("PASS · geometry, contact points, CPA, guard bands");
