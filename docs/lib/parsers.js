// Input parsing: CSV / TSV, .npy (little-endian numeric), .json.
// Everything stays in the browser; nothing is uploaded.

function numeric(token) {
  const v = Number(token);
  return Number.isFinite(v) ? v : NaN;
}

// Returns array of columns; each column becomes a series.
export function parseDelimited(text, name = 'data.csv') {
  const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (!lines.length) throw new Error(`${name}: пустой файл`);

  const counts = { ',': 0, ';': 0, '\t': 0, ' ': 0 };
  for (const ch of lines[0]) if (ch in counts) counts[ch] += 1;
  const delim = Object.keys(counts).sort((a, b) => counts[b] - counts[a])[0];
  const sep = counts[delim] > 0 ? delim : ',';

  let rows = lines.map((l) => l.split(sep).map((c) => c.trim()));
  // drop a header row if the first row is not numeric
  const firstNumeric = rows[0].every((c) => c === '' || Number.isFinite(Number(c)));
  if (!firstNumeric) rows = rows.slice(1);
  if (!rows.length) throw new Error(`${name}: нет числовых строк`);

  const width = Math.max(...rows.map((r) => r.length));
  const cols = [];
  for (let c = 0; c < width; c++) {
    const out = [];
    for (const row of rows) {
      const cell = row[c];
      if (cell === undefined || cell === '') continue;
      const v = numeric(cell);
      if (Number.isFinite(v)) out.push(v);
    }
    if (out.length >= 8) cols.push({ name: width === 1 ? name : `${name}#${c + 1}`, values: out });
  }
  if (!cols.length) throw new Error(`${name}: не найдено числовых колонок`);
  return cols;
}

const NPY_DTYPES = {
  '<f4': Float32Array,
  '<f8': Float64Array,
  '|f4': Float32Array,
  '|f8': Float64Array,
  '<i4': Int32Array,
  '<i8': BigInt64Array,
  '|i4': Int32Array,
  '|i8': BigInt64Array,
  '<u4': Uint32Array,
  '|u4': Uint32Array,
};

// Minimal .npy reader: magic, header dict (descr / fortran_order / shape), payload.
export function parseNpy(buffer, name = 'data.npy') {
  const bytes = new Uint8Array(buffer);
  const magic = String.fromCharCode(...bytes.subarray(1, 6));
  if (bytes[0] !== 0x93 || magic !== 'NUMPY') {
    throw new Error(`${name}: это не .npy`);
  }
  const major = bytes[6];
  const headerLenSize = major === 1 ? 2 : 4;
  const view = new DataView(buffer);
  const headerLen = major === 1
    ? view.getUint16(8, true)
    : view.getUint32(8, true);
  const headerStart = 8 + headerLenSize;
  const header = new TextDecoder('latin1').decode(bytes.subarray(headerStart, headerStart + headerLen));

  const descr = /'descr':\s*'([^']+)'/.exec(header)?.[1];
  const fortran = /'fortran_order':\s*(True|False)/.exec(header)?.[1] === 'True';
  const shapeRaw = /'shape':\s*\(([^)]*)\)/.exec(header)?.[1] ?? '';
  const shape = shapeRaw.split(',').map((s) => s.trim()).filter(Boolean).map(Number);

  if (!descr) throw new Error(`${name}: в заголовке нет descr`);
  const Ctor = NPY_DTYPES[descr];
  if (!Ctor) throw new Error(`${name}: тип ${descr} не поддержан (f4, f8, i4, i8, u4)`);
  if (fortran) throw new Error(`${name}: fortran_order не поддержан`);

  const offset = headerStart + headerLen;
  const itemsize = descr.includes('8') ? 8 : 4;
  const available = Math.floor((bytes.length - offset) / itemsize);
  const count = shape.length ? shape.reduce((a, b) => a * b, 1) : available;
  const raw = bytes.subarray(offset, offset + count * itemsize);

  let typed;
  if (Ctor === BigInt64Array) {
    const big = new BigInt64Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
    typed = Float64Array.from(big, (v) => Number(v));
  } else {
    typed = new Ctor(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
  }

  if (shape.length <= 1) {
    return [{ name, values: Array.from(typed) }];
  }
  const rows = shape[0];
  const cols = count / rows;
  const out = [];
  for (let c = 0; c < cols; c++) {
    const col = new Array(rows);
    for (let r = 0; r < rows; r++) col[r] = Number(typed[r * cols + c]);
    out.push({ name: `${name}#${c + 1}`, values: col });
  }
  return out;
}

export function parseJson(text, name = 'data.json') {
  const obj = JSON.parse(text);
  const grab = (v) => (Array.isArray(v) ? v.map(Number).filter(Number.isFinite) : null);
  if (Array.isArray(obj)) {
    const flat = grab(obj);
    if (!flat) throw new Error(`${name}: ожидался массив чисел`);
    return [{ name, values: flat }];
  }
  if (Array.isArray(obj.series)) {
    return obj.series
      .map((s, i) => ({ name: s.name || `${name}#${i + 1}`, values: grab(s.values) || [] }))
      .filter((s) => s.values.length >= 8);
  }
  const cols = [];
  for (const [k, v] of Object.entries(obj)) {
    const arr = grab(v);
    if (arr && arr.length >= 8) cols.push({ name: k, values: arr });
  }
  if (!cols.length) throw new Error(`${name}: не найдено числовых массивов`);
  return cols;
}

export function parseFile(name, bufferOrText) {
  const lower = name.toLowerCase();
  if (lower.endsWith('.npy')) return parseNpy(bufferOrText, name);
  const text = typeof bufferOrText === 'string' ? bufferOrText : new TextDecoder().decode(bufferOrText);
  if (lower.endsWith('.json')) return parseJson(text, name);
  return parseDelimited(text, name);
}
