import { test } from "node:test";
import assert from "node:assert/strict";
import { project, pick } from "../js/map.js";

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
