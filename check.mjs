// SPDX-License-Identifier: MIT
import assert from 'node:assert/strict';

const width = 512;
const attention = 4 * width ** 2; // Q, K, V, output
const feedForward = 2 * width * 2048;
const block = attention + feedForward + 2 * width;
const parameters = 9216 * width + 14 * block + width;
assert.equal(parameters, 48_773_632);
console.log('V2 parameters:', parameters);

// One-based end positions, counting overlapping windows by Unicode code point.
export function repeatedEnds(text) {
  const points = Array.from(text);
  const seen = new Set();
  const ends = [];
  for (let end = 4; end <= points.length; end++) {
    const key = points.slice(end - 4, end).join('');
    if (seen.has(key)) ends.push(end);
    seen.add(key);
  }
  return ends;
}
assert.deepEqual(repeatedEnds(String.fromCodePoint(0x10000).repeat(6)), [5, 6]);

// Exhibit observations only: temperature, penalty, count, repeated ends.
const observations = [
  [0.20, 1.00, 28, [14, 15, 23, 24, 25, 26, 27, 42, 43, 45, 46, 47, 48, 49,
    50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63]],
  [0.20, 1.30, 3, [62, 63, 64]],
  [0.85, 1.00, 3, [52, 53, 54]],
  [0.85, 1.30, 0, []],
];
for (const [temperature, penalty, count, ends] of observations) {
  assert.equal(ends.length, count);
  ends.forEach((end, i) => {
    assert.ok(Number.isInteger(end) && end <= 64 && end > (ends[i - 1] ?? 4));
  });
  console.log(temperature.toFixed(2), penalty.toFixed(2), `${ends.length}/${64 - 4 + 1}`);
}
