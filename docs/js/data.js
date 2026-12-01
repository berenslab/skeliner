// Reads a cell written by docs/build.py: cell.json (counts, logs, sites and
// where each array lies in the bundle) and cell.bin (the arrays, gzipped).
// No DOM and no three.js here, so it runs as it is in deno.

const TYPES = {
  uint8: Uint8Array,
  uint16: Uint16Array,
  uint32: Uint32Array,
  float32: Float32Array,
};

export async function fetchJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return res.json();
}

// The bundle's bytes; a server may already have unzipped them.
async function fetchBundle(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const bytes = new Uint8Array(await res.arrayBuffer());
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes.buffer;
  const stream = new Blob([bytes])
    .stream()
    .pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).arrayBuffer();
}

export async function loadCell(base) {
  const [meta, buffer] = await Promise.all([
    fetchJSON(`${base}/cell.json`),
    fetchBundle(`${base}/cell.bin`),
  ]);
  const spec = meta.arrays;
  const get = (name) =>
    new TYPES[spec[name].dtype](buffer, spec[name].offset, spec[name].length);

  const nV = spec.positions.shape[1];
  const faces = decodeFaces(get("faces"), spec.faces.count);
  const cell = {
    meta,
    nV,
    nF: faces.length / 3,
    q: decodePositions(get("positions"), nV),
    faces,
    birth: get("birth"),
    death: get("death"),
    moves: [],
    overrides: [],
    labels: {},
    skeleton: {
      nodes: get("skel_nodes"),
      edges: get("skel_edges"),
      radius: get("skel_radius"),
    },
  };
  for (let i = 0; spec[`moved${i}_ids`]; i++) {
    cell.moves.push({
      stage: spec[`moved${i}_ids`].stage,
      ids: get(`moved${i}_ids`),
      q: get(`moved${i}_positions`),
    });
  }
  for (let i = 0; spec[`override${i}_faces`]; i++) {
    cell.overrides.push({
      stage: spec[`override${i}_faces`].stage,
      faces: get(`override${i}_faces`),
      verts: get(`override${i}_verts`),
    });
  }
  for (const name of Object.keys(spec)) {
    if (name.startsWith("label_")) cell.labels[name.slice(6)] = get(name);
  }
  return cell;
}

// Positions: per axis, zigzagged differences on a uint16 grid → (x, y, z)
// grid coordinates per vertex.
export function decodePositions(z, n) {
  const out = new Uint16Array(n * 3);
  for (let a = 0; a < 3; a++) {
    let q = 0;
    for (let i = 0; i < n; i++) {
      const v = z[a * n + i];
      q = (q + ((v >>> 1) ^ -(v & 1))) & 0xffff;
      out[i * 3 + a] = q;
    }
  }
  return out;
}

// Face corners: LEB128 codes, each how far behind the next new vertex the
// corner's vertex lies (0: the next new one).
export function decodeFaces(bytes, count) {
  const out = new Uint32Array(count);
  let i = 0;
  let next = 0;
  for (let k = 0; k < count; k++) {
    let v = 0;
    let mul = 1;
    let b;
    do {
      b = bytes[i++];
      v += (b & 0x7f) * mul;
      mul *= 128;
    } while (b & 0x80);
    out[k] = v === 0 ? next++ : next - v;
  }
  return out;
}

// Grid coordinates as they stood at *stage*: the moves of later stages
// undone.
export function quantisedAt(cell, stage) {
  const q = cell.q.slice();
  const moves = [...cell.moves].sort((a, b) => b.stage - a.stage);
  for (const m of moves) {
    if (m.stage <= stage) continue;
    for (let i = 0; i < m.ids.length; i++) {
      const v = 3 * m.ids[i];
      q[v] = m.q[3 * i];
      q[v + 1] = m.q[3 * i + 1];
      q[v + 2] = m.q[3 * i + 2];
    }
  }
  return q;
}

// Per face, the row of its override at *stage* (-1: none); null if none.
export function overrideRows(cell, stage) {
  let rows = null;
  for (const [k, o] of cell.overrides.entries()) {
    if (o.stage !== stage) continue;
    rows ??= new Int32Array(cell.nF).fill(-1);
    for (let i = 0; i < o.faces.length; i++) rows[o.faces[i]] = (k << 24) | i;
  }
  return rows;
}

// The faces drawn at *stage*, split into layers: classify(f) gives a face's
// layer, or -1 to leave it out.  Returns one Uint32Array of vertex ids per
// layer.
export function partition(cell, stage, classify, nLayers) {
  const { birth, death, faces, nF } = cell;
  const rows = overrideRows(cell, stage);
  const layer = new Int16Array(nF).fill(-1);
  const counts = new Uint32Array(nLayers);
  for (let f = 0; f < nF; f++) {
    if (birth[f] > stage || stage >= death[f]) continue;
    const c = classify(f);
    if (c < 0) continue;
    layer[f] = c;
    counts[c]++;
  }
  const out = Array.from(counts, (n) => new Uint32Array(3 * n));
  const at = new Uint32Array(nLayers);
  for (let f = 0; f < nF; f++) {
    const c = layer[f];
    if (c < 0) continue;
    const dst = out[c];
    let j = at[c];
    const r = rows ? rows[f] : -1;
    if (r >= 0) {
      const o = cell.overrides[r >>> 24].verts;
      const i = 3 * (r & 0xffffff);
      dst[j++] = o[i];
      dst[j++] = o[i + 1];
      dst[j++] = o[i + 2];
    } else {
      dst[j++] = faces[3 * f];
      dst[j++] = faces[3 * f + 1];
      dst[j++] = faces[3 * f + 2];
    }
    at[c] = j;
  }
  return out;
}

// What the build summed for its check: the grid coordinates of every corner
// of every face drawn at *stage*.
export function checksum(cell, stage) {
  const q = quantisedAt(cell, stage);
  const [all] = partition(cell, stage, () => 0, 1);
  const sum = [0, 0, 0];
  for (let k = 0; k < all.length; k++) {
    const v = 3 * all[k];
    sum[0] += q[v];
    sum[1] += q[v + 1];
    sum[2] += q[v + 2];
  }
  return sum;
}
