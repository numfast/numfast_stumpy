// NumFast WebGPU demo — WGSL kernels.
// The same mathematics as numfast/src/Compute/Sliding/_lib/sliding.py:
// a workgroup of 256 threads produces 256 consecutive outputs, the T tile is
// loaded into workgroup memory once and reused by all threads.

export const BLOCK = 256;
export const CMAX = 1024;

export const DOT_WGSL = /* wgsl */ `
struct Params { n: u32, m: u32, nout: u32, nchunks: u32 };
@group(0) @binding(0) var<storage, read> T: array<f32>;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;

const BLOCK: u32 = 256u;
const CMAX: u32 = 1024u;

var<workgroup> sT: array<f32, BLOCK + CMAX>;
var<workgroup> sQ: array<f32, CMAX>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wid: vec3<u32>) {
  let base = wid.x * BLOCK;
  var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;

  for (var c = 0u; c < P.nchunks; c = c + 1u) {
    let c0 = c * CMAX;
    let clen = min(CMAX, P.m - c0);

    for (var i = li; i < clen; i = i + BLOCK) { sQ[i] = Q[c0 + i]; }

    let tlen = BLOCK + clen;
    for (var i = li; i < tlen; i = i + BLOCK) {
      let idx = base + c0 + i;
      sT[i] = select(0.0, T[idx], idx < P.n);
    }
    workgroupBarrier();

    var j = 0u;
    loop {
      if (j + 4u > clen) { break; }
      a0 = a0 + sQ[j] * sT[li + j];
      a1 = a1 + sQ[j + 1u] * sT[li + j + 1u];
      a2 = a2 + sQ[j + 2u] * sT[li + j + 2u];
      a3 = a3 + sQ[j + 3u] * sT[li + j + 3u];
      j = j + 4u;
    }
    loop {
      if (j >= clen) { break; }
      a0 = a0 + sQ[j] * sT[li + j];
      j = j + 1u;
    }
    workgroupBarrier();
  }

  let o = base + li;
  if (o < P.nout) { O[o] = a0 + a1 + a2 + a3; }
}
`;

// dot + sum + sum of squares in one pass: the tile load costs, not the extra
// accumulators. Feeds both the distance profile and rolling statistics.
export const MASS_WGSL = /* wgsl */ `
struct Params { n: u32, m: u32, nout: u32, nchunks: u32 };
@group(0) @binding(0) var<storage, read> T: array<f32>;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read_write> OD: array<f32>;
@group(0) @binding(3) var<storage, read_write> OS: array<f32>;
@group(0) @binding(4) var<storage, read_write> OQ: array<f32>;
@group(0) @binding(5) var<uniform> P: Params;

const BLOCK: u32 = 256u;
const CMAX: u32 = 1024u;

var<workgroup> sT: array<f32, BLOCK + CMAX>;
var<workgroup> sQ: array<f32, CMAX>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wid: vec3<u32>) {
  let base = wid.x * BLOCK;
  var d0 = 0.0; var d1 = 0.0; var d2 = 0.0; var d3 = 0.0;
  var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;
  var q0 = 0.0; var q1 = 0.0; var q2 = 0.0; var q3 = 0.0;

  for (var c = 0u; c < P.nchunks; c = c + 1u) {
    let c0 = c * CMAX;
    let clen = min(CMAX, P.m - c0);

    for (var i = li; i < clen; i = i + BLOCK) { sQ[i] = Q[c0 + i]; }

    let tlen = BLOCK + clen;
    for (var i = li; i < tlen; i = i + BLOCK) {
      let idx = base + c0 + i;
      sT[i] = select(0.0, T[idx], idx < P.n);
    }
    workgroupBarrier();

    var j = 0u;
    loop {
      if (j + 4u > clen) { break; }
      let t0 = sT[li + j];
      let t1 = sT[li + j + 1u];
      let t2 = sT[li + j + 2u];
      let t3 = sT[li + j + 3u];
      d0 = d0 + sQ[j] * t0;
      d1 = d1 + sQ[j + 1u] * t1;
      d2 = d2 + sQ[j + 2u] * t2;
      d3 = d3 + sQ[j + 3u] * t3;
      s0 = s0 + t0; s1 = s1 + t1; s2 = s2 + t2; s3 = s3 + t3;
      q0 = q0 + t0 * t0; q1 = q1 + t1 * t1;
      q2 = q2 + t2 * t2; q3 = q3 + t3 * t3;
      j = j + 4u;
    }
    loop {
      if (j >= clen) { break; }
      let t = sT[li + j];
      d0 = d0 + sQ[j] * t;
      s0 = s0 + t;
      q0 = q0 + t * t;
      j = j + 1u;
    }
    workgroupBarrier();
  }

  let o = base + li;
  if (o < P.nout) {
    OD[o] = d0 + d1 + d2 + d3;
    OS[o] = s0 + s1 + s2 + s3;
    OQ[o] = q0 + q1 + q2 + q3;
  }
}
`;

// (dot, sum, sumsq) -> distance profile, rolling mean, rolling std.
// Constant-subsequence rules match stumpy: both constant -> 0, one -> m.
export const FIN_WGSL = /* wgsl */ `
struct Fin { m: f32, muq: f32, sigq: f32, qconst: u32, nout: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read> OD: array<f32>;
@group(0) @binding(1) var<storage, read> OS: array<f32>;
@group(0) @binding(2) var<storage, read> OQ: array<f32>;
@group(0) @binding(3) var<storage, read_write> D: array<f32>;
@group(0) @binding(4) var<storage, read_write> MEAN: array<f32>;
@group(0) @binding(5) var<storage, read_write> STD: array<f32>;
@group(0) @binding(6) var<uniform> F: Fin;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= F.nout) { return; }
  let mt = OS[i] / F.m;
  var var_t = OQ[i] / F.m - mt * mt;
  if (var_t < 0.0) { var_t = 0.0; }
  let sig_t = sqrt(var_t);
  MEAN[i] = mt;
  STD[i] = sig_t;

  var d2: f32;
  if (sig_t < 1e-7) {
    if (F.qconst == 1u) { d2 = 0.0; } else { d2 = F.m; }
  } else if (F.qconst == 1u) {
    d2 = F.m;
  } else {
    let denom = max(F.m * F.sigq * sig_t, 1e-14);
    var rho = (OD[i] - F.m * F.muq * mt) / denom;
    rho = min(rho, 1.0);
    d2 = abs(2.0 * F.m * (1.0 - rho));
  }
  D[i] = sqrt(d2);
}
`;

// Workgroup argmin over a distance profile: partials are reduced on the host
// (a few thousand entries), which keeps the kernel single-pass.
export const ARGMIN_WGSL = /* wgsl */ `
struct Params { nout: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<storage, read> D: array<f32>;
@group(0) @binding(1) var<storage, read_write> OV: array<f32>;
@group(0) @binding(2) var<storage, read_write> OI: array<u32>;
@group(0) @binding(3) var<uniform> P: Params;

var<workgroup> sv: array<f32, 256>;
var<workgroup> si: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wid: vec3<u32>) {
  let i = wid.x * 256u + li;
  var best = 3.402823466e+38;
  var bidx = 4294967295u;
  if (i < P.nout) { best = D[i]; bidx = i; }
  sv[li] = best;
  si[li] = bidx;
  workgroupBarrier();

  var s: u32 = 128u;
  loop {
    if (s == 0u) { break; }
    if (li < s) {
      let a = sv[li];
      let b = sv[li + s];
      if (b < a) { sv[li] = b; si[li] = si[li + s]; }
    }
    workgroupBarrier();
    s = s / 2u;
  }

  if (li == 0u) { OV[wid.x] = sv[0]; OI[wid.x] = si[0]; }
}
`;

// ---------------------------------------------------------------------------
// Full matrix profile (STUMP) on the GPU.
//
// One workgroup owns 256 consecutive diagonals; each thread walks one diagonal
// and keeps QT incrementally (one multiply-add per step, not a dot product).
// At every step all threads sit at the same row i = k, so the workgroup can
// reduce those 256 distances and write ONE value per row — no atomics, no
// per-diagonal kernel launches.
//
// Trivial matches are excluded by construction: diagonals start at the
// exclusion zone, so |i - j| < excl never enters the reduction.
export const STUMP_WGSL = /* wgsl */ `
struct SP { n: u32, m: u32, nout: u32, dBase: u32, nWG: u32, excl: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<storage, read> T: array<f32>;
@group(0) @binding(1) var<storage, read> MEAN: array<f32>;
@group(0) @binding(2) var<storage, read> STD: array<f32>;
@group(0) @binding(3) var<storage, read_write> PART: array<f32>;
@group(0) @binding(4) var<storage, read_write> PARTI: array<u32>;
@group(0) @binding(5) var<uniform> P: SP;

var<workgroup> sv: array<f32, 256>;
var<workgroup> si: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wid: vec3<u32>) {
  let m = P.m;
  let nout = P.nout;
  let d = P.dBase + wid.x * 256u + li;

  var qt = 0.0;
  if (d < nout) {
    var acc = 0.0;
    for (var j = 0u; j < m; j = j + 1u) { acc = acc + T[j] * T[d + j]; }
    qt = acc;
  }

  for (var k = 0u; k < nout; k = k + 1u) {
    var d2 = 3.4e38;
    var jj = 4294967295u;
    if (d < nout && k + d < nout) {
      let j = k + d;
      let mi = MEAN[k];
      let si_ = STD[k];
      let mj = MEAN[j];
      let sj = STD[j];
      if (sj < 1e-7) {
        d2 = select(f32(m), 0.0, si_ < 1e-7);
        jj = j;
      } else if (si_ < 1e-7) {
        d2 = f32(m);
        jj = j;
      } else {
        let denom = max(f32(m) * si_ * sj, 1e-14);
        var rho = (qt - f32(m) * mi * mj) / denom;
        rho = min(rho, 1.0);
        d2 = abs(2.0 * f32(m) * (1.0 - rho));
        jj = j;
      }
    }

    sv[li] = d2;
    si[li] = jj;
    workgroupBarrier();
    var s = 128u;
    loop {
      if (s == 0u) { break; }
      if (li < s) {
        let bv = sv[li + s];
        let bi = si[li + s];
        if (bv < sv[li] || (bv == sv[li] && bi < si[li])) {
          sv[li] = bv;
          si[li] = bi;
        }
      }
      workgroupBarrier();
      s = s / 2u;
    }
    if (li == 0u) {
      PART[k * P.nWG + wid.x] = sv[0];
      PARTI[k * P.nWG + wid.x] = si[0];
    }
    workgroupBarrier();

    // Recurrence drifts in f32 over a long diagonal; restart it from an exact
    // dot product every 128 steps so near-ties do not flip the argmin.
    if (d < nout && k + d < nout) {
      if ((k & 127u) == 0u) {
        // exact value for the NEXT row, since this block prepares k+1
        let k1 = k + 1u;
        var acc = 0.0;
        for (var j = 0u; j < m; j = j + 1u) { acc = acc + T[k1 + j] * T[k1 + d + j]; }
        qt = acc;
      } else {
        qt = qt - T[k] * T[k + d] + T[k + m] * T[k + m + d];
      }
    }
  }
}
`;

// Collapse the per-workgroup partials into a profile and its neighbour indices.
export const STUMP_REDUCE_WGSL = /* wgsl */ `
struct RP { nout: u32, nWG: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read> PART: array<f32>;
@group(0) @binding(1) var<storage, read> PARTI: array<u32>;
@group(0) @binding(2) var<storage, read_write> PROF: array<f32>;
@group(0) @binding(3) var<storage, read_write> IDX: array<u32>;
@group(0) @binding(4) var<uniform> R: RP;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= R.nout) { return; }
  var best = 3.4e38;
  var bestI = 4294967295u;
  for (var w = 0u; w < R.nWG; w = w + 1u) {
    let v = PART[i * R.nWG + w];
    let j = PARTI[i * R.nWG + w];
    if (v < best || (v == best && j < bestI)) { best = v; bestI = j; }
  }
  if (best > 1e30) {
    PROF[i] = 3.4e38;
    IDX[i] = 4294967295u;
  } else {
    PROF[i] = sqrt(best);
    IDX[i] = bestI;
  }
}
`;


// ---------------------------------------------------------------------------
// Double-float (df32): every number is a pair of float32, hi + lo, carrying
// about 48 bits of mantissa. Enough to match a float64 reference to ~1e-12.
//
// Built on error-free transformations: twoSum / quickTwoSum (Knuth) and
// twoProd with Dekker splitting (WGSL has no guaranteed fused multiply-add).
// ---------------------------------------------------------------------------
export const DF_COMMON = /* wgsl */ `
fn df_split(a: f32) -> vec2<f32> {
  let c = 4097.0 * a;              // 2^12 + 1
  let hi = c - (c - a);
  return vec2<f32>(hi, a - hi);
}

fn twoSum(a: f32, b: f32) -> vec2<f32> {
  let s = a + b;
  let bb = s - a;
  let e = (a - (s - bb)) + (b - bb);
  return vec2<f32>(s, e);
}

fn quickTwoSum(a: f32, b: f32) -> vec2<f32> {
  let s = a + b;
  let e = b - (s - a);
  return vec2<f32>(s, e);
}

// product of two float32 with the exact rounding error
fn twoProd(a: f32, b: f32) -> vec2<f32> {
  let p = a * b;
  let sa = df_split(a);
  let sb = df_split(b);
  let e = ((sa.x * sb.x - p) + sa.x * sb.y + sa.y * sb.x) + sa.y * sb.y;
  return vec2<f32>(p, e);
}

fn dfAdd(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  let s = twoSum(a.x, b.x);
  let e = s.y + a.y + b.y;
  return quickTwoSum(s.x, e);
}

fn dfMul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  let p = twoProd(a.x, b.x);
  let e = p.y + a.x * b.y + a.y * b.x;
  return quickTwoSum(p.x, e);
}
`;

// Sliding dot product accumulated in double-float. Writes hi and lo parts so
// the host can rebuild a float64 without losing the extra bits.
export const DOT_DF_WGSL = /* wgsl */ `
struct Params { n: u32, m: u32, nout: u32, nchunks: u32 };
@group(0) @binding(0) var<storage, read> T: array<f32>;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read_write> OHI: array<f32>;
@group(0) @binding(3) var<storage, read_write> OLO: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

const BLOCK: u32 = 256u;
const CMAX: u32 = 1024u;

var<workgroup> sT: array<f32, BLOCK + CMAX>;
var<workgroup> sQ: array<f32, CMAX>;

${DF_COMMON}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wid: vec3<u32>) {
  let base = wid.x * BLOCK;
  var acc = vec2<f32>(0.0, 0.0);

  for (var c = 0u; c < P.nchunks; c = c + 1u) {
    let c0 = c * CMAX;
    let clen = min(CMAX, P.m - c0);

    for (var i = li; i < clen; i = i + BLOCK) { sQ[i] = Q[c0 + i]; }

    let tlen = BLOCK + clen;
    for (var i = li; i < tlen; i = i + BLOCK) {
      let idx = base + c0 + i;
      sT[i] = select(0.0, T[idx], idx < P.n);
    }
    workgroupBarrier();

    for (var j = 0u; j < clen; j = j + 1u) {
      let p = twoProd(sQ[j], sT[li + j]);
      acc = dfAdd(acc, p);
    }
    workgroupBarrier();
  }

  let o = base + li;
  if (o < P.nout) {
    OHI[o] = acc.x;
    OLO[o] = acc.y;
  }
}
`;
