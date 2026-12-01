// The walkthrough: each <section data-step> of the page shows one step of
// sk.preprocess in the view beside it, the step the reader has scrolled to.

import { fetchJSON, loadCell, partition, quantisedAt } from "./data.js";
import { balls, ellipsoid, principalAxes, segments, sphere, View } from "./view.js";

// Colours as the skeliner viewer gives them (skeliner/viewer/viewer.py).
const MESH = [0.55, 0.55, 0.6];
const SOMA = [0.835, 0.318, 0.506];
const ORGANELLE = [0.2, 1.0, 0.533];
const POCKET = [1.0, 0.15, 0.15];
const ISOLATED = [0.098, 0.62, 0.439];
const EXPANDED = [0.851, 0.349, 0.149];
const NEURITES = [
  [0.224, 0.529, 0.898],
  [0.247, 0.773, 0.831],
  [0.565, 0.522, 0.914],
  [0.133, 0.133, 0.765],
];
const SKELETON = [1.0, 0.4, 0.1];
const AXIS_UP = [
  [1.0, 0.3, 0.3],
  [0.098, 0.62, 0.439],
  [0.3, 0.3, 1.0],
];
const AXIS_DOWN = [
  [0.6, 0, 0],
  [0.05, 0.35, 0.25],
  [0, 0, 0.6],
];
// What a step does to the faces: taken out (the viewer's cut red) and added
// (gold), apart from each other and from every colour drawn beside them.
const TAKEN = [1.0, 0.25, 0.25];
const ADDED = [1.0, 0.65, 0.0];
// Pieces of arbor apart from the cell (cut off by a patch, broken off at a
// gap), in turn: apart from each other and from every colour drawn with
// them — the patches' axes, taken out, added, the tips, the grey surface —
// by at least 11 in OKLab ΔE (×100).
const PIECES = [
  [0.85, 0.15, 0.85],
  [0.0, 0.85, 1.0],
  [0.133, 0.133, 0.765],
  [0.45, 0.1, 0.9],
];
const WHITE = [0.95, 0.95, 0.95];
const SEE_THROUGH = 0.3;

const fmt = (n) => Number(n).toLocaleString("en-US");

// Uint32Arrays end to end, the nulls left out.
const concat = (parts) => {
  const kept = parts.filter(Boolean);
  const out = new Uint32Array(kept.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of kept) {
    out.set(p, at);
    at += p.length;
  }
  return out;
};
const um = (nm, d = 1) => (nm / 1000).toFixed(d);

// A palette colour as the view shows it: three.js takes (r, g, b) as linear
// and writes sRGB.
const css = (c) =>
  `rgb(${c
    .map((x) => Math.round(255 * (x <= 0.0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - 0.055)))
    .join(",")})`;

// ── the steps ────────────────────────────────────────────────────────

function makeSteps(cell, toScene) {
  const L = cell.labels;
  const B = cell.birth;
  const D = cell.death;
  const M = cell.meta;
  const C = M.counts;
  const site = (list) => list ?? [];

  const neurites = Array.from({ length: Math.min(C.neurites, 12) }, (_, i) => ({
    name: C.neurites > 1 ? `neurite ${i + 1}` : "neurite",
    color: NEURITES[i % NEURITES.length],
    test: (f) => L.kind[f] === 3 && L.index[f] === i,
  }));
  const components = ({ organelles = true } = {}) => [
    { name: "organelles", color: ORGANELLE, test: (f) => L.kind[f] === 2, visible: organelles },
    { name: "soma", color: SOMA, test: (f) => L.kind[f] === 1 },
    ...neurites,
    // white: the viewer's grey would vanish on the grey surface
    { name: "discarded", color: WHITE, test: (f) => L.kind[f] === 4 },
  ];
  // the pieces apart, a colour each; past four, the colours go round
  const nPieces = Math.min(C.pieces, PIECES.length);
  const pieces = Array.from({ length: nPieces }, (_, k) => ({
    name: C.pieces > nPieces ? `pieces ${k + 1}, ${k + 1 + nPieces}, …` : `piece ${k + 1}`,
    color: PIECES[k],
    test: (f) => L.piece[f] > 0 && (L.piece[f] - 1) % nPieces === k,
  }));

  // the pieces the patches cut off, largest first; the last colour takes
  // the rest when there are more pieces than colours
  const nCut = Math.min(C.cut_pieces ?? 0, PIECES.length);
  const cutOff = (what) =>
    Array.from({ length: nCut }, (_, k) => ({
      name: C.cut_pieces > 1 ? `${what}, piece ${k + 1}${k === nCut - 1 && C.cut_pieces > nCut ? "+" : ""}` : what,
      color: PIECES[k],
      test: k === nCut - 1 ? (f) => L.cut[f] >= k + 1 : (f) => L.cut[f] === k + 1,
    }));

  const soma = M.soma;
  const somaSite = soma
    ? [{ center: soma.center, radius: soma.axes[0] * 1.3, label: "soma" }]
    : [];
  const somaExtras = () => {
    if (!soma) return [];
    const out = [
      ellipsoid(toScene(soma.center), soma.axes.map((a) => a / 1000), soma.R, SOMA),
    ];
    if (soma.nucleus) {
      out.push(sphere(toScene(soma.nucleus.center), soma.nucleus.peak_r / 1000, [0.565, 0.522, 0.914], 0.45));
    }
    return out;
  };
  const gapExtras = () => {
    const pairs = [];
    const ends = [];
    for (const g of M.gaps) {
      pairs.push(...toScene(g.a), ...toScene(g.b));
      ends.push(...toScene(g.a), ...toScene(g.b));
    }
    if (!pairs.length) return [];
    const r = new Float32Array(ends.length / 3).fill((C.median_edge / 1000) * 0.6);
    return [segments(pairs, WHITE), balls(ends, r, WHITE)];
  };
  const skeletonExtras = () => {
    const s = cell.skeleton;
    const nodes = new Float32Array(s.nodes.length);
    for (let i = 0; i < s.nodes.length; i += 3) {
      nodes.set(toScene([s.nodes[i], s.nodes[i + 1], s.nodes[i + 2]]), i);
    }
    const pairs = new Float32Array(s.edges.length * 3);
    for (let e = 0; e < s.edges.length; e++) {
      pairs.set(nodes.subarray(3 * s.edges[e], 3 * s.edges[e] + 3), 3 * e);
    }
    const r = Float32Array.from(s.radius, (x) => x / 1000);
    const out = [segments(pairs, SKELETON, { onTop: false })];
    // the soma's node carries one radius, the sphere's; drawn instead as the
    // ellipsoid it stands for, with its three axes
    const ss = M.skel_soma;
    if (ss && ss.node !== null && ss.node !== undefined) {
      r[ss.node] = 0;
      const c = toScene(ss.center);
      const axes = ss.axes.map((a) => a / 1000);
      out.push(
        ellipsoid(c, axes, ss.R, SKELETON, { solid: true, opacity: 0.3 }),
        principalAxes(c, axes, ss.R, WHITE),
      );
    }
    out.push(balls(nodes, r, SKELETON, 0.35));
    return out;
  };

  return {
    intro: { title: "The raw mesh", opens: "cell", stages: [0], opacity: 1, layers: () => [] },
    patches: {
      title: "Parallel patches",
      opens: "site",
      ghost: true,
      stages: [0, 1],
      layers: (s) =>
        s === 0
          ? [
              ...[0, 1, 2].flatMap((a) => [
                { name: `${"XYZ"[a]} patch, facing +${"xyz"[a]}`, color: AXIS_UP[a], test: (f) => L.patch[f] === 2 * a + 1 },
                { name: `${"XYZ"[a]} patch, facing −${"xyz"[a]}`, color: AXIS_DOWN[a], test: (f) => L.patch[f] === 2 * a + 2 },
              ]),
              ...cutOff("cut off by the patches"),
            ]
          : [{ name: "stitched across the seam", color: ADDED, test: (f) => B[f] === 1 }, ...cutOff("joined back")],
      sites: () => [...site(M.sites.cut_off), ...site(M.sites.patches)],
    },
    organelles: {
      title: "Organelles",
      opens: "cell",
      stages: [1],
      layers: () => [
        { name: "pocket", color: POCKET, test: (f) => L.organelle[f] === 1 },
        { name: "isolated", color: ISOLATED, test: (f) => L.organelle[f] === 2 },
        { name: "grown", color: EXPANDED, test: (f) => L.organelle[f] === 3 },
      ],
      sites: () => somaSite,
    },
    soma: {
      title: "Soma",
      opens: "site",
      stages: [1],
      layers: () => [{ name: "soma", color: SOMA, test: (f) => L.soma[f] === 1 }],
      extras: somaExtras,
      sites: () => somaSite,
    },
    fusions: {
      title: "Fusions",
      opens: "site",
      stages: [1],
      layers: () => [{ name: "fusion", color: TAKEN, test: (f) => L.fusion[f] > 0 }],
      sites: () => site(M.sites.fusions),
    },
    gaps: {
      title: "Pieces apart, and their gaps",
      opens: "site",
      stages: [1],
      layers: () => [
        { name: "gap tip on the piece", color: WHITE, test: (f) => L.tip[f] > 0 && L.tip[f] % 2 === 0 },
        { name: "gap tip on the cell", color: [0.95, 0.8, 0.35], test: (f) => L.tip[f] > 0 && L.tip[f] % 2 === 1 },
        ...pieces,
      ],
      extras: gapExtras,
      sites: () => site(M.sites.gaps),
    },
    bridges: {
      title: "Bridging the gaps",
      opens: "site",
      stages: [1, 2],
      layers: (s) => [
        s === 1
          ? { name: "peeled to a clean rim", color: TAKEN, test: (f) => D[f] === 2 }
          : { name: "bridge", color: ADDED, test: (f) => B[f] === 2 },
        ...pieces,
      ],
      // the gaps step's places, so before and after show in place
      sites: () => site(M.sites.gaps),
    },
    defuse: {
      title: "Removing the fusions",
      opens: "site",
      ghost: true,
      stages: [2, 3],
      layers: (s) => (s === 2 ? [{ name: "fusion, taken out", color: TAKEN, test: (f) => D[f] === 3 }] : []),
      // the fusions step's places, so before and after show in place
      sites: () => site(M.sites.fusions),
    },
    breakup: {
      title: "Breaking the mesh up",
      opens: "cell",
      stages: [3],
      opacity: 0.6,
      layers: () => components(),
      sites: () => [...somaSite, ...site(M.sites.discarded)],
    },
    fill: {
      title: "Filling the holes",
      opens: "site",
      stages: [3, 4],
      // the holes are the organelles' mouths: shown with them, through a
      // see-through surface; unticked, the organelles leave the bare holes
      layers: (s) => [
        ...(s === 4 ? [{ name: "patch", color: ADDED, test: (f) => B[f] === 4 }] : []),
        { name: "organelles", color: ORGANELLE, test: (f) => L.kind[f] === 2, hides: true },
      ],
      sites: () => site(M.sites.holes),
    },
    isolate: {
      title: "Cutting the organelles free",
      opens: "cell",
      stages: [5],
      opacity: 0.6,
      layers: () => components(),
      sites: () => somaSite,
    },
    compact: {
      title: "Compacting",
      opens: "cell",
      stages: [5],
      opacity: 0.6,
      layers: () => components(),
    },
    preprocess: {
      title: "All in one call",
      opens: "cell",
      stages: [5],
      opacity: 0.6,
      layers: () => components(),
    },
    skeleton: {
      title: "The skeleton",
      opens: "cell",
      stages: [5],
      opacity: 0.15,
      layers: () => [{ name: "organelles", color: ORGANELLE, test: (f) => L.kind[f] === 2, visible: false, hides: true }],
      extras: skeletonExtras,
      sites: () => somaSite,
    },
  };
}

// ── the page ─────────────────────────────────────────────────────────

function facts(meta) {
  const c = meta.counts;
  const s = meta.soma;
  return {
    ...c,
    label: meta.label,
    source: meta.source || "—",
    skeliner: meta.skeliner,
    built: meta.built,
    raw_faces: c.stages[0].faces,
    raw_vertices: c.stages[0].vertices,
    final_faces: c.stages[5].faces,
    clean_faces: c.clean.faces,
    clean_vertices: c.clean.vertices,
    soma_axes: s ? s.axes.map((a) => um(a)).join(" × ") : "—",
    nucleus_r: s?.nucleus ? um(s.nucleus.peak_r) : "—",
    skel_soma_axes: meta.skel_soma ? meta.skel_soma.axes.map((a) => um(a)).join(" × ") : "—",
    gap_dists: meta.gaps.map((g) => `${Math.round(g.dist)} nm`).join(", ") || "—",
  };
}

function fillText(meta) {
  const f = facts(meta);
  for (const el of document.querySelectorAll("[data-c]")) {
    const v = f[el.dataset.c];
    el.textContent = typeof v === "number" ? fmt(v) : (v ?? "?");
  }
  for (const el of document.querySelectorAll("[data-log]")) {
    const keys = el.dataset.log.split(/\s+/);
    el.textContent = keys
      .map((k) => meta.logs[k])
      .filter(Boolean)
      .join("\n");
    // a call the run skipped (no gaps to bridge, say) printed nothing
    const box = el.closest("details");
    if (box) box.hidden = !el.textContent;
  }
}

// A step the cell has nothing to show for points to a cell that has.
function pointElsewhere(meta, cells, pick) {
  for (const sec of document.querySelectorAll("section[data-needs]")) {
    const need = sec.dataset.needs;
    if ((meta.counts[need] ?? 0) > 0) continue;
    const p = document.createElement("p");
    p.className = "none";
    p.append("This cell has none. ");
    const other = cells.find((c) => c.slug !== pick.slug && (c.has?.[need] ?? 0) > 0);
    if (other) {
      const a = document.createElement("a");
      a.href = `?cell=${encodeURIComponent(other.slug)}#${sec.id}`;
      a.textContent = `See this step on another cell: ${other.label} →`;
      p.append(a);
    }
    sec.querySelector("h2").after(p);
  }
}

// A few colours for Python, by regular expression; enough for these lines.
function highlight() {
  const rules = [
    [/#.*$/gm, "c"],
    [/"[^"\n]*"/g, "s"],
    [/\b(import|as|from|if|for|in|None|True|False)\b/g, "k"],
    [/\b\d+(\.\d+)?\b/g, "n"],
  ];
  for (const el of document.querySelectorAll("pre code.py")) {
    const src = el.textContent;
    const marks = new Array(src.length).fill(null);
    for (const [re, cls] of rules) {
      for (const m of src.matchAll(re)) {
        if (marks.slice(m.index, m.index + m[0].length).some((x) => x)) continue;
        for (let i = m.index; i < m.index + m[0].length; i++) marks[i] = cls;
      }
    }
    let html = "";
    let open = null;
    for (let i = 0; i <= src.length; i++) {
      const cls = i < src.length ? marks[i] : null;
      if (cls !== open) {
        if (open) html += "</span>";
        if (cls) html += `<span class="${cls}">`;
        open = cls;
      }
      if (i < src.length) html += src[i].replace(/[&<>]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[ch]);
    }
    el.innerHTML = html;
  }
}

async function main() {
  highlight();
  const loading = document.getElementById("loading");
  const params = new URLSearchParams(location.search);
  const cells = await fetchJSON("data/cells.json");
  const pick = cells.find((c) => c.slug === params.get("cell")) ?? cells[0];

  const select = document.getElementById("cell-select");
  if (cells.length > 1) {
    for (const c of cells) {
      const o = document.createElement("option");
      o.value = c.slug;
      o.textContent = `${c.label} · ${fmt(c.faces)} faces`;
      o.selected = c === pick;
      select.append(o);
    }
    select.hidden = false;
    select.addEventListener("change", () => {
      params.set("cell", select.value);
      location.search = params.toString();
    });
  }

  const cell = await loadCell(`data/${pick.slug}`);
  const meta = cell.meta;
  fillText(meta);
  pointElsewhere(meta, cells, pick);

  // the scene: micrometres, the cell's box centred on the origin
  const { min, step } = meta.quant;
  const centre = min.map((m, a) => m + 32767.5 * step[a]);
  const toScene = (p) => p.map((x, a) => (x - centre[a]) / 1000);
  const radius = Math.hypot(...step.map((s) => (s * 65535) / 2)) / 1000;
  const vertexCache = new Map();
  const verticesAt = (s) => {
    const key = cell.moves.filter((m) => m.stage > s).map((m) => m.stage).join();
    if (!vertexCache.has(key)) {
      const q = quantisedAt(cell, s);
      const xyz = new Float32Array(q.length);
      for (let i = 0; i < q.length; i++) {
        const a = i % 3;
        xyz[i] = (min[a] + q[i] * step[a] - centre[a]) / 1000;
      }
      vertexCache.set(key, xyz);
    }
    return vertexCache.get(key);
  };

  const view = new View(document.getElementById("view"));
  view.setRange(radius);
  view.frame([0, 0, 0], radius, 0, [0.45, -1, 0.2]);
  const steps = makeSteps(cell, toScene);

  const hud = {
    title: document.getElementById("hud-title"),
    stage: document.getElementById("hud-stage"),
    toggle: document.getElementById("hud-toggle"),
    legend: document.getElementById("hud-legend"),
    sites: document.getElementById("hud-sites"),
    siteLabel: document.getElementById("site-label"),
    opacity: document.getElementById("opacity"),
    overlays: document.getElementById("overlay-opacity"),
  };
  const STAGE_NAMES = {
    0: "the raw mesh",
    1: "after the parallel patches",
    2: "after the bridges",
    3: "after the fusions",
    4: "after the fill",
    5: "the cleaned mesh",
  };

  let current = null;
  let stage = null;
  let siteIndex = -1;
  const shown = {};

  function draw() {
    const step = steps[current];
    const specs = step.layers(stage);
    const tests = specs.map((l) => l.test);
    const n = specs.length;
    const classify = (f) => {
      for (let i = 0; i < n; i++) if (tests[i](f)) return i + 1;
      return 0;
    };
    const indices = partition(cell, stage, classify, n + 1);
    // after the repair, the faces it took out stay as a faint ghost
    const [before, after] = step.stages;
    if (step.ghost && stage === after) {
      specs.push({ name: "taken out by this step", color: TAKEN, opacity: 0.3, ghost: true });
      indices.push(
        partition(cell, before, (f) => (cell.death[f] === after ? 0 : -1), 1)[0],
      );
    }
    const visible = specs.map((l) => shown[`${current}:${l.name}`] ?? l.visible ?? true);
    // the surface is every face drawn, the coloured layers over it; a layer
    // that hides takes its faces out of the surface while it is off (the
    // organelles, to see the holes they fill), and a ghost is no surface
    const surface = concat([
      indices[0],
      ...specs.map((l, i) => (l.ghost || (l.hides && !visible[i]) ? null : indices[i + 1])),
    ]);
    view.setVertices(verticesAt(stage));
    const layers = [
      { index: surface, color: MESH, surface: true },
      ...specs.map((l, i) => ({
        index: indices[i + 1],
        color: l.color,
        opacity: l.opacity,
        ghost: !!l.ghost,
        visible: visible[i],
      })),
    ];
    view.setLayers(layers);
    view.setSurfaceOpacity(Number(hud.opacity.value));
    view.setOverlayOpacity(Number(hud.overlays.value));
    view.setExtras(step.extras ? step.extras(stage) : []);

    hud.legend.replaceChildren();
    layers.forEach((l, i) => {
      const count = l.index.length / 3;
      if (i > 0 && count === 0) return;
      const name = i === 0 ? "surface" : specs[i - 1].name;
      const li = document.createElement("li");
      const box = document.createElement("input");
      box.type = "checkbox";
      box.checked = l.visible !== false;
      box.addEventListener("change", () => {
        if (i > 0) shown[`${current}:${name}`] = box.checked;
        if (i > 0 && specs[i - 1].hides) draw();
        else view.setLayerVisible(i, box.checked);
      });
      const sw = document.createElement("span");
      sw.className = "swatch";
      sw.style.background = css(l.color);
      const label = document.createElement("label");
      label.append(box, sw, ` ${name} `);
      const num = document.createElement("span");
      num.className = "num";
      num.textContent = `${fmt(count)} faces`;
      label.append(num);
      li.append(label);
      hud.legend.append(li);
    });
    hud.stage.textContent = STAGE_NAMES[stage];
    for (const b of hud.toggle.querySelectorAll("button")) {
      b.setAttribute("aria-pressed", String(Number(b.dataset.at) === step.stages.indexOf(stage)));
    }
    showSite();
  }

  function sitesNow() {
    const step = steps[current];
    return step.sites ? step.sites(stage) : [];
  }

  function showSite() {
    const list = sitesNow();
    hud.sites.hidden = list.length === 0;
    if (!list.length) return;
    if (siteIndex >= list.length) siteIndex = list.length - 1;
    hud.siteLabel.textContent =
      siteIndex < 0 ? `${fmt(list.length)} to look at` : `${siteIndex + 1} / ${list.length} · ${list[siteIndex].label}`;
  }

  function goSite(delta) {
    const list = sitesNow();
    if (!list.length) return;
    siteIndex = siteIndex < 0 ? (delta > 0 ? 0 : list.length - 1) : (siteIndex + delta + list.length) % list.length;
    flyTo(list[siteIndex]);
    showSite();
  }

  // A place with as much again round it, and at least a few micrometres:
  // enough to see what it sits on.
  function flyTo(s) {
    view.frame(toScene(s.center), Math.max((s.radius / 1000) * 2, 1.5), 900, s.look);
  }

  // A stop is a step and which of its stages the text there is about: a
  // step that repairs has two, what it found (before) and its repair
  // (after), and moving between them leaves the camera where it is.
  function activate(key, at = 0) {
    const step = steps[key];
    if (!step) return;
    const s = step.stages[Math.min(at, step.stages.length - 1)];
    for (const el of document.querySelectorAll("[data-stop]")) {
      const here = el.closest("[data-step]").dataset.step === key;
      el.classList.toggle("active", here && Number(el.dataset.at ?? 0) === at);
    }
    if (key === current) {
      if (s !== stage) {
        stage = s;
        draw();
      }
      return;
    }
    current = key;
    stage = s;
    siteIndex = -1;
    hud.title.textContent = step.title;
    hud.toggle.hidden = step.stages.length < 2;
    hud.opacity.value = String(step.opacity ?? SEE_THROUGH);
    draw();
    // a step about a place opens on its first one; a step about the whole
    // cell (or a cell with no such place) shows the whole cell
    if (step.opens === "site" && sitesNow().length) goSite(1);
    else view.frame([0, 0, 0], radius, 900);
  }

  hud.toggle.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    const s = steps[current].stages[Number(b.dataset.at)];
    if (s === undefined || s === stage) return;
    stage = s;
    draw();
  });
  document.getElementById("site-prev").addEventListener("click", () => goSite(-1));
  document.getElementById("site-next").addEventListener("click", () => goSite(1));
  document.getElementById("whole").addEventListener("click", () => {
    siteIndex = -1;
    view.frame([0, 0, 0], radius);
    showSite();
  });
  hud.opacity.addEventListener("input", () => view.setSurfaceOpacity(Number(hud.opacity.value)));
  // unlike the surface's, which each step sets for its own view, the
  // overlays' opacity stays as the reader set it
  hud.overlays.addEventListener("input", () => view.setOverlayOpacity(Number(hud.overlays.value)));

  // The viewer's keys: X, Y, Z look along an axis (R from the other side),
  // [ and ] step through the step's places, F focuses on the one shown (or
  // the whole cell).
  let axisNow = { axis: "z", sign: 1 };
  document.addEventListener("keydown", (e) => {
    const tag = e.target?.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === "x" || k === "y" || k === "z" || k === "r") {
      axisNow = k === "r" ? { axis: axisNow.axis, sign: -axisNow.sign } : { axis: k, sign: 1 };
      view.axisView(axisNow.axis, axisNow.sign, [0, 0, 0], radius);
    } else if (e.key === "]") goSite(1);
    else if (e.key === "[") goSite(-1);
    else if (k === "f") {
      const list = sitesNow();
      if (siteIndex >= 0 && list[siteIndex]) flyTo(list[siteIndex]);
      else view.frame([0, 0, 0], radius);
    } else return;
    e.preventDefault();
  });

  // a stop is shown once it crosses a band across the text: a third of the
  // way down, or below the view when the view sits on top (narrow screens)
  const narrow = globalThis.matchMedia("(max-width: 900px)").matches;
  const observer = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        const key = e.target.closest("[data-step]").dataset.step;
        activate(key, Number(e.target.dataset.at ?? 0));
      }
    },
    { rootMargin: narrow ? "-68% 0px -27% 0px" : "-35% 0px -60% 0px" },
  );
  for (const el of document.querySelectorAll("[data-stop]")) observer.observe(el);
  activate(document.querySelector("[data-step]").dataset.step, 0);
  loading.hidden = true;
}

main().catch((err) => {
  const el = document.getElementById("loading");
  el.hidden = false;
  el.textContent = `Could not load the cell: ${err.message}`;
  console.error(err);
});
