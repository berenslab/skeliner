# Interactive docs

<https://berenslab.github.io/skeliner/> walks through `sk.preprocess` one
step at a time on a real cell, with a 3D view of what each step finds and
changes. GitHub Pages publishes this folder as it is (branch `main`, folder
`/docs`; `.nojekyll` keeps Jekyll out): `index.html`, `style.css`, `js/` and
the cells' pre-built data in `data/`. Nothing is computed on a server or in
the browser beyond drawing; three.js comes from jsDelivr.

## Build a cell's data

```bash
python docs/build.py path/to/mesh.obj --slug bc \
    --label "Bipolar cell" --source "EyeWire II"
```

This runs `preprocess`' steps one call at a time, stops unless the result
equals `sk.preprocess(mesh, compact=True)`, skeletonizes, and writes
`data/<slug>/cell.json` + `cell.bin` (~4 bytes a face, gzipped) and adds
the cell to `data/cells.json`. The first cell listed is the page's default;
with more than one, the page offers a menu (`?cell=<slug>`).

## Look at it before it is published

A browser does not let a page opened from disk (`file://`) read its data
files, so locally it needs any static file server, as Pages is one:

```bash
python -m http.server -d docs 8000   # then open http://localhost:8000
```
