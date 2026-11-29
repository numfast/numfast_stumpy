// Turns a distance profile into an answer a person can read:
// "here is where this pattern repeats, and here is where nothing looks like it".

// Non-maximum suppression: matches closer than excl to each other are the same
// event, not separate ones.
export function topMatches(profile, { m, topK = 5, exclFactor = 0.5, skipAround = 0 }) {
  const excl = Math.max(1, Math.floor(m * exclFactor));
  const order = Array.from(profile, (v, i) => ({ i, v })).sort((a, b) => a.v - b.v);
  const picked = [];
  for (const c of order) {
    if (c.i <= skipAround + excl && c.i >= skipAround - excl) continue; // trivial self-match
    if (picked.some((p) => Math.abs(p.i - c.i) < excl)) continue;
    picked.push(c);
    if (picked.length >= topK) break;
  }
  return picked;
}

// Lowest values with a minimum separation: the motifs of a matrix profile.
export function lowest(profile, topK = 3, minSep = 1) {
  const order = Array.from(profile, (v, i) => ({ i, v }))
    .filter((p) => Number.isFinite(p.v))
    .sort((a, b) => a.v - b.v);
  const picked = [];
  for (const c of order) {
    if (picked.some((p) => Math.abs(p.i - c.i) < minSep)) continue;
    picked.push(c);
    if (picked.length >= topK) break;
  }
  return picked;
}

export function profileStats(profile) {
  let min = Infinity;
  let max = -Infinity;
  let maxIdx = 0;
  let minIdx = 0;
  let sum = 0;
  let count = 0;
  for (let i = 0; i < profile.length; i++) {
    const v = profile[i];
    if (!Number.isFinite(v)) continue;
    count++;
    sum += v;
    if (v < min) { min = v; minIdx = i; }
    if (v > max) { max = v; maxIdx = i; }
  }
  return { min, max, minIdx, maxIdx, mean: sum / Math.max(1, count) };
}

// Share of positions that are "close" to the template, as a percentage.
export function repeatShare(profile, threshold) {
  let n = 0;
  let total = 0;
  for (let i = 0; i < profile.length; i++) {
    if (!Number.isFinite(profile[i])) continue;
    total++;
    if (profile[i] <= threshold) n++;
  }
  return n / Math.max(1, total);
}
