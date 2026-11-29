// Pure-JS tests for the parts that do not need a GPU: reference maths,
// parsers and synthetic data. Run: node tools/node-test.mjs

import { dot, distanceProfile, argmin, maxAbsDiff } from '../lib/reference.js';
import { parseDelimited, parseNpy, parseJson, parseFile } from '../lib/parsers.js';
import { ecgLike, randomWalk, sensorBatch, rng } from '../lib/synth.js';

let pass = 0;
let fail = 0;
const check = (name, ok, detail = '') => {
  if (ok) { pass++; console.log(`  ok   ${name}`); }
  else { fail++; console.log(`  FAIL ${name} ${detail}`); }
};

// ---- reference maths --------------------------------------------------------
{
  const T = Float64Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
  const Q = Float64Array.from([1, 2, 3]);
  const d = dot(T, Q);
  check('dot length', d.length === 6, `got ${d.length}`);
  check('dot first', Math.abs(d[0] - (1 * 1 + 2 * 2 + 3 * 3)) < 1e-12, String(d[0]));
  check('dot last', Math.abs(d[5] - (6 * 1 + 7 * 2 + 8 * 3)) < 1e-12, String(d[5]));
}

{
  // A subsequence matched against itself has zero distance.
  const T = ecgLike(4000, 3);
  const Q = T.subarray(0, 100);
  const r = distanceProfile(T, Q);
  check('self-match distance is zero', r.d[0] < 1e-9, String(r.d[0]));
  check('profile length', r.d.length === 4000 - 100 + 1, String(r.d.length));
  const a = argmin(r.d);
  check('argmin of self-match is 0', a.index === 0, String(a.index));
}

{
  // stumpy constant rules: both constant -> 0, exactly one constant -> sqrt(m).
  const m = 50;
  const flat = new Float64Array(500).fill(0.3);
  const r1 = distanceProfile(flat, flat.subarray(0, m));
  check('both constant -> 0', r1.d.every((v) => v === 0));

  const mixed = new Float64Array(500);
  for (let i = 0; i < 500; i++) mixed[i] = i < 100 ? 0.3 : Math.sin(i / 10);
  const r2 = distanceProfile(mixed, new Float64Array(m).fill(0.3));
  // index 0 is constant on both sides -> 0; index 300 is a non-constant window
  check('constant query vs constant window -> 0', Math.abs(r2.d[0]) < 1e-9, String(r2.d[0]));
  check('constant query vs varying window -> sqrt(m)',
        Math.abs(r2.d[300] - Math.sqrt(m)) < 1e-6, String(r2.d[300]));
}

{
  // Distance is bounded by sqrt(2m) for z-normalized data.
  const T = randomWalk(3000, 5);
  const Q = T.subarray(0, 120);
  const { d } = distanceProfile(T, Q);
  // z-normalised distance is bounded by 2*sqrt(m) (rho can be negative)
  const bound = 2 * Math.sqrt(120) + 1e-6;
  check('distance bounded by 2*sqrt(m)', Math.max(...d) <= bound, `max ${Math.max(...d)}`);
}

// ---- parsers ----------------------------------------------------------------
{
  const csv = 'idx,a,b\n0,1.5,10\n1,2.5,11\n2,3.5,12\n3,4.5,13\n4,5.5,14\n5,6.5,15\n6,7.5,16\n7,8.5,17\n8,9.5,18\n';
  const cols = parseDelimited(csv, 'x.csv');
  check('csv columns', cols.length === 3, String(cols.length));
  check('csv rows', cols[1].values.length === 9, String(cols[1].values.length));
  check('csv value', Math.abs(cols[1].values[2] - 3.5) < 1e-12, String(cols[1].values[2]));
}

{
  const tsv = '0\t1\n1\t2\n2\t3\n3\t4\n4\t5\n5\t6\n6\t7\n7\t8\n';
  const cols = parseDelimited(tsv, 'x.tsv');
  check('tsv columns', cols.length === 2, String(cols.length));
}

{
  const semicolon = 'a;b\n1;2\n2;3\n3;4\n4;5\n5;6\n6;7\n7;8\n8;9\n';
  const cols = parseDelimited(semicolon, 'x.csv');
  check('semicolon delimiter', cols.length === 2 && cols[0].values[0] === 1, JSON.stringify(cols.map((c) => c.values.length)));
}

function npy(arr, descr) {
  const header = `{'descr': '${descr}', 'fortran_order': False, 'shape': (${arr.length},), }`;
  const pad = 64 - ((10 + header.length + 1) % 64);
  const head = header + ' '.repeat(pad) + '\n';
  const enc = new TextEncoder().encode(head);
  const out = new Uint8Array(10 + enc.length + arr.byteLength);
  out.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0], 0);
  new DataView(out.buffer).setUint16(8, enc.length, true);
  out.set(enc, 10);
  out.set(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength), 10 + enc.length);
  return out.buffer;
}

{
  const a = Float32Array.from({ length: 16 }, (_, i) => i * 0.5);
  const cols = parseNpy(npy(a, '<f4'), 'x.npy');
  check('npy f4 length', cols[0].values.length === 16, String(cols[0].values.length));
  check('npy f4 value', Math.abs(cols[0].values[5] - 2.5) < 1e-6, String(cols[0].values[5]));

  const b = Float64Array.from({ length: 8 }, (_, i) => i / 4);
  const cols2 = parseNpy(npy(b, '<f8'), 'y.npy');
  check('npy f8 value', Math.abs(cols2[0].values[7] - 1.75) < 1e-12, String(cols2[0].values[7]));
}

{
  const cols = parseJson(JSON.stringify({ a: [1, 2, 3, 4, 5, 6, 7, 8], b: [8, 7, 6, 5, 4, 3, 2, 1] }), 'x.json');
  check('json object', cols.length === 2 && cols[0].values.length === 8, String(cols.length));
}

{
  const cols = parseFile('x.csv', 'a\n1\n2\n3\n4\n5\n6\n7\n8\n');
  check('parseFile csv', cols.length === 1 && cols[0].values.length === 8, String(cols[0]?.values?.length));
}

// ---- synthetic data ---------------------------------------------------------
{
  const a = ecgLike(1000, 42);
  const b = ecgLike(1000, 42);
  check('ecg deterministic', maxAbsDiff(a, b) === 0);
  check('ecg length', a.length === 1000);

  const batch = sensorBatch(5, 500);
  check('sensorBatch shape', batch.length === 5 && batch[0].data.length === 500);

  const r1 = rng(1);
  const r2 = rng(1);
  check('rng deterministic', r1() === r2());
}

console.log(`\n${fail === 0 ? 'PASS' : 'FAIL'} — ${pass} passed, ${fail} failed`);
process.exitCode = fail === 0 ? 0 : 1;
