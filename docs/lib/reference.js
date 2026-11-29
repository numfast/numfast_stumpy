// CPU reference: the same definitions in plain float64 JavaScript.
// Used for correctness checks and as the timing baseline on the same device.

export function dot(T, Q) {
  const n = T.length;
  const m = Q.length;
  const nout = n - m + 1;
  const out = new Float64Array(nout);
  for (let i = 0; i < nout; i++) {
    let s = 0;
    for (let j = 0; j < m; j++) s += Q[j] * T[i + j];
    out[i] = s;
  }
  return out;
}

function meanStd(view) {
  let s = 0;
  let s2 = 0;
  for (let i = 0; i < view.length; i++) {
    const v = view[i];
    s += v;
    s2 += v * v;
  }
  const mean = s / view.length;
  return { mean, std: Math.sqrt(Math.max(0, s2 / view.length - mean * mean)) };
}

// Mirrors stumpy.core._calculate_squared_distance:
// both constant -> 0, exactly one constant -> m, else 2m(1 - rho) with rho<=1.
export function distanceProfile(T, Q) {
  const n = T.length;
  const m = Q.length;
  const nout = n - m + 1;
  const q = meanStd(Q);
  const d = new Float64Array(nout);
  const mean = new Float64Array(nout);
  const std = new Float64Array(nout);
  const qconst = q.std < 1e-7;

  for (let i = 0; i < nout; i++) {
    const ts = meanStd(T.subarray(i, i + m));
    mean[i] = ts.mean;
    std[i] = ts.std;
    if (ts.std < 1e-7) {
      d[i] = qconst ? 0 : Math.sqrt(m);
      continue;
    }
    if (qconst) {
      d[i] = Math.sqrt(m);
      continue;
    }
    let qt = 0;
    for (let j = 0; j < m; j++) qt += Q[j] * T[i + j];
    const denom = Math.max(m * q.std * ts.std, 1e-14);
    const rho = Math.min((qt - m * q.mean * ts.mean) / denom, 1);
    d[i] = Math.sqrt(Math.abs(2 * m * (1 - rho)));
  }
  return { d, mean, std };
}

export function argmin(values) {
  let best = Infinity;
  let index = -1;
  for (let i = 0; i < values.length; i++) {
    if (values[i] < best) {
      best = values[i];
      index = i;
    }
  }
  return { index, distance: best };
}

export function maxAbsDiff(a, b) {
  const n = Math.min(a.length, b.length);
  let worst = 0;
  for (let i = 0; i < n; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > worst) worst = d;
  }
  return worst;
}

export function maxAbs(a) {
  let worst = 0;
  for (let i = 0; i < a.length; i++) {
    const v = Math.abs(a[i]);
    if (v > worst) worst = v;
  }
  return worst;
}
