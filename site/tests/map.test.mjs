import { test } from "node:test";
import assert from "node:assert/strict";
import { project, pick, zoomAbout, labelCount } from "../js/map.js";

const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} != ${b}`);

test("no rotation: a point on the z axis moves toward the viewer and grows", () => {
  const [x, y, z] = project([0.5, 0.5, 0], 0, 0);
  close(x, 0.5); close(y, 0.5); close(z, 0);
  const near = project([0.5, 0, 1], 0, 0);
  assert.ok(near[0] > 0.5);  // perspective: nearer points spread out
});

test("a quarter turn of yaw swaps x and z", () => {
  const [x, , z] = project([1, 0, 0], Math.PI / 2, 0, 1e9);
  close(x, 0); close(z, -1);
});

test("pick returns the nearest point inside the radius, else -1", () => {
  const screen = Float32Array.from([10, 10, 0, 50, 50, 0, 52, 49, 0]);
  assert.equal(pick(screen, 51, 50, 5), 1);
  assert.equal(pick(screen, 200, 200, 5), -1);
});

test("zooming about a point keeps that point where it is on screen", () => {
  const view = { zoom: 1, ox: 10, oy: -5 }, cx = 200, cy = 150, px = 260, py = 90, s = 100;
  const u = (px - cx - view.ox) / (s * view.zoom), v = (py - cy - view.oy) / (s * view.zoom);  // model point under the cursor
  const z = zoomAbout(view, px, py, cx, cy, 3);
  close(z.zoom, 3);
  close(cx + z.ox + u * s * z.zoom, px);
  close(cy + z.oy + v * s * z.zoom, py);
});

test("zoom is clamped and labels grow with it", () => {
  assert.equal(zoomAbout({ zoom: 1, ox: 0, oy: 0 }, 0, 0, 0, 0, 1000).zoom, 12);
  assert.equal(zoomAbout({ zoom: 1, ox: 0, oy: 0 }, 0, 0, 0, 0, 0.001).zoom, 0.6);
  assert.equal(labelCount(1, 300), 24);
  assert.ok(labelCount(4, 300) > 200);
  assert.equal(labelCount(12, 300), 300);
});
