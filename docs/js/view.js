// The 3D view: one set of vertices; the surface drawn from them, the
// coloured layers over it (each its own index into them), and the extras a
// step adds (lines, the soma's ellipsoid, the skeleton).  The camera works
// as the skeliner viewer's does (skeliner/viewer/viewer.html): it turns
// freely about its target, right-click (or Ctrl/Cmd-click) centres on the
// point under the pointer, and an axis gizmo shows which way it faces.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const BACKGROUND = 0x0a0f1a;
const GIZMO_SIZE = 96;

export class View {
  constructor(host) {
    this.host = host;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(globalThis.devicePixelRatio || 1, 2));
    host.appendChild(this.renderer.domElement);
    const dom = this.renderer.domElement;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(BACKGROUND);
    this.camera = new THREE.PerspectiveCamera(60, 1, 0.01, 10000);
    this.camera.up.set(0, 0, 1);
    this.scene.add(this.camera);
    // the viewer's lights, the key light riding with the camera
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.4));
    const key = new THREE.DirectionalLight(0xffffff, 0.8);
    key.position.set(1, 1, 1);
    this.camera.add(key);
    const fill = new THREE.DirectionalLight(0xffffff, 0.3);
    fill.position.set(-1, -0.5, -1);
    this.scene.add(fill);

    // OrbitControls zooms and pans; turning is the viewer's own (no pole)
    this.controls = new OrbitControls(this.camera, dom);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.1;
    this.controls.enableRotate = false;
    this.turning(dom);
    this.recentring(dom);
    dom.addEventListener("contextmenu", (e) => e.preventDefault());

    this.raycaster = new THREE.Raycaster();
    this.positions = null;
    this.normals = null;
    this.layers = [];
    this.extras = new THREE.Group();
    this.scene.add(this.extras);
    this.flight = null;
    this.gizmo = makeGizmo(host);

    new ResizeObserver(() => this.resize()).observe(host);
    this.resize();
    const tick = (t) => {
      this.fly(t);
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
      this.gizmo.render(this.camera);
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  resize() {
    const w = this.host.clientWidth || 1;
    const h = this.host.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  // Near and far as the viewer sets them for a scene of this radius.
  setRange(radius) {
    this.camera.near = radius * 0.001;
    this.camera.far = radius * 10;
    this.camera.updateProjectionMatrix();
  }

  // The viewer's turn: a drag turns the camera about its own up and right
  // axes round the target, the up axis turning with it, so every direction
  // can be reached; one finger on a touch screen does the same.
  turning(dom) {
    const down = new Set();
    let last = null;
    dom.addEventListener("pointerdown", (e) => {
      down.add(e.pointerId);
      const plain = e.button === 0 && !e.shiftKey && !e.ctrlKey && !e.metaKey;
      last = plain && down.size === 1 ? { x: e.clientX, y: e.clientY } : null;
    });
    globalThis.addEventListener("pointermove", (e) => {
      if (!last || down.size !== 1) return;
      const dx = e.clientX - last.x;
      const dy = e.clientY - last.y;
      last = { x: e.clientX, y: e.clientY };
      if (dx || dy) {
        this.flight = null;
        this.turn(dx, dy);
      }
    });
    const up = (e) => {
      down.delete(e.pointerId);
      last = null;
    };
    globalThis.addEventListener("pointerup", up);
    globalThis.addEventListener("pointercancel", up);
  }

  turn(dx, dy) {
    const speed = 0.005;
    const cam = this.camera;
    const target = this.controls.target;
    const offset = cam.position.clone().sub(target);
    const qx = new THREE.Quaternion().setFromAxisAngle(cam.up, -dx * speed);
    const right = new THREE.Vector3().crossVectors(cam.up, offset).normalize();
    const qy = new THREE.Quaternion().setFromAxisAngle(right, -dy * speed);
    offset.applyQuaternion(qx).applyQuaternion(qy);
    cam.up.applyQuaternion(qx).applyQuaternion(qy);
    cam.position.copy(target).add(offset);
    cam.lookAt(target);
  }

  // The viewer's recentre: a right-click (or Ctrl/Cmd-click) that does not
  // drag puts the target on the surface under the pointer, the camera
  // keeping its distance and direction; the pan OrbitControls began on the
  // press is undone first.
  recentring(dom) {
    dom.addEventListener("pointerdown", (e) => {
      if (e.shiftKey) return;
      const right = e.button === 2;
      const ctrl = e.button === 0 && (e.ctrlKey || e.metaKey);
      if (!right && !ctrl) return;
      const at = { x: e.clientX, y: e.clientY };
      const target = this.controls.target.clone();
      const position = this.camera.position.clone();
      const onUp = (u) => {
        dom.removeEventListener("pointerup", onUp);
        if (Math.hypot(u.clientX - at.x, u.clientY - at.y) > 5) return;
        this.controls.target.copy(target);
        this.camera.position.copy(position);
        const hit = this.pick(u.clientX, u.clientY);
        if (!hit) return;
        this.flight = null;
        const offset = this.camera.position.clone().sub(this.controls.target);
        this.controls.target.copy(hit);
        this.camera.position.copy(hit).add(offset);
        this.controls.update();
      };
      dom.addEventListener("pointerup", onUp);
    });
  }

  // The nearest visible surface point under the pointer (client pixels).
  pick(x, y) {
    const r = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((x - r.left) / (r.width || 1)) * 2 - 1,
      -((y - r.top) / (r.height || 1)) * 2 + 1,
    );
    this.camera.updateMatrixWorld();
    this.raycaster.setFromCamera(ndc, this.camera);
    // surfaces only: a line's pick reach is a scene unit (a micrometre)
    const targets = [...this.layers.filter((m) => m.visible), this.extras];
    let best = null;
    for (const t of targets) {
      const [h] = this.raycaster
        .intersectObject(t, true)
        .filter((x) => x.object.isMesh && x.object.visible);
      if (h && (!best || h.distance < best.distance)) best = h;
    }
    return best ? best.point : null;
  }

  // The vertices every layer draws, in the scene's units.
  setVertices(xyz) {
    if (!this.positions || this.positions.count * 3 !== xyz.length) {
      this.positions = new THREE.BufferAttribute(xyz, 3);
      this.normals = new THREE.BufferAttribute(new Float32Array(xyz.length), 3);
    } else {
      this.positions.array.set(xyz);
      this.positions.needsUpdate = true;
    }
  }

  // layers: [{index: Uint32Array, color: [r, g, b], surface, ghost,
  // opacity, visible}].  The surface is every face drawn; a coloured layer
  // is drawn over its own faces of the surface (offset towards the camera,
  // as the viewer draws its overlays), so fading it shows the surface
  // under it; a ghost is faces no longer in the surface, drawn faintly.
  setLayers(layers) {
    for (const m of this.layers) {
      this.scene.remove(m);
      m.geometry.dispose();
      m.material.dispose();
    }
    this.computeNormals(layers.filter((l) => l.surface || l.ghost).map((l) => l.index));
    this.layers = layers.map((l) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", this.positions);
      g.setAttribute("normal", this.normals);
      g.setIndex(new THREE.BufferAttribute(l.index, 1));
      const over = !l.surface;
      const mat = new THREE.MeshPhongMaterial({
        color: new THREE.Color(...l.color),
        shininess: 30,
        side: THREE.DoubleSide,
        polygonOffset: over,
        polygonOffsetFactor: over ? -2 : 0,
        polygonOffsetUnits: over ? -4 : 0,
      });
      const m = new THREE.Mesh(g, mat);
      m.frustumCulled = false;
      m.visible = l.visible !== false;
      m.userData.surface = !!l.surface;
      m.userData.opacity = l.opacity ?? 1;
      this.scene.add(m);
      return m;
    });
    this.setSurfaceOpacity(this.surfaceOpacity ?? 0.35);
    this.setOverlayOpacity(this.overlayOpacity ?? 1);
  }

  setSurfaceOpacity(a) {
    this.surfaceOpacity = a;
    for (const m of this.layers) {
      if (!m.userData.surface) continue;
      const see = a < 0.999;
      m.material.transparent = see;
      m.material.opacity = a;
      m.material.depthWrite = !see;
      m.renderOrder = see ? 2 : 0;
      m.material.needsUpdate = true;
    }
  }

  // The coloured layers' opacity, each relative to its own (a ghost stays
  // fainter than the rest); at 0 only the surface under them is left.
  setOverlayOpacity(a) {
    this.overlayOpacity = a;
    for (const m of this.layers) {
      if (m.userData.surface) continue;
      const o = m.userData.opacity * a;
      const see = o < 0.999;
      m.material.transparent = see;
      m.material.opacity = o;
      m.material.depthWrite = !see;
      m.renderOrder = see ? 3 : 1;
      m.material.needsUpdate = true;
    }
  }

  setLayerVisible(i, on) {
    if (this.layers[i]) this.layers[i].visible = on;
  }

  // Area-weighted vertex normals over every face of the given indices.
  computeNormals(indices) {
    const p = this.positions.array;
    const n = this.normals.array;
    n.fill(0);
    for (const idx of indices) {
      for (let k = 0; k < idx.length; k += 3) {
        const a = 3 * idx[k];
        const b = 3 * idx[k + 1];
        const c = 3 * idx[k + 2];
        const ux = p[b] - p[a];
        const uy = p[b + 1] - p[a + 1];
        const uz = p[b + 2] - p[a + 2];
        const vx = p[c] - p[a];
        const vy = p[c + 1] - p[a + 1];
        const vz = p[c + 2] - p[a + 2];
        const nx = uy * vz - uz * vy;
        const ny = uz * vx - ux * vz;
        const nz = ux * vy - uy * vx;
        for (const v of [a, b, c]) {
          n[v] += nx;
          n[v + 1] += ny;
          n[v + 2] += nz;
        }
      }
    }
    for (let v = 0; v < n.length; v += 3) {
      const l = Math.hypot(n[v], n[v + 1], n[v + 2]) || 1;
      n[v] /= l;
      n[v + 1] /= l;
      n[v + 2] /= l;
    }
    this.normals.needsUpdate = true;
  }

  // The step's extras, replacing the last step's.
  setExtras(objects) {
    for (const o of [...this.extras.children]) {
      this.extras.remove(o);
      o.traverse((x) => {
        x.geometry?.dispose();
        x.material?.dispose();
      });
    }
    for (const o of objects) this.extras.add(o);
  }

  // Look at a sphere (centre, radius) from *look* (a direction from the
  // centre towards the camera, seen with z up), or from where the camera
  // looks now, as it is turned.
  frame(center, radius, ms = 700, look = null) {
    const c = new THREE.Vector3(...center);
    const dir = look
      ? new THREE.Vector3(...look)
      : this.camera.position.clone().sub(this.controls.target);
    if (dir.lengthSq() === 0) dir.set(0, -1, 0);
    dir.normalize();
    const fov = THREE.MathUtils.degToRad(this.camera.fov);
    const fit = radius / Math.sin(Math.min(fov, fov * this.camera.aspect) / 2);
    const to = c.clone().addScaledVector(dir, fit * 1.05);
    const toUp = look ? new THREE.Vector3(0, 0, 1) : this.camera.up.clone();
    if (ms <= 0) {
      this.controls.target.copy(c);
      this.camera.position.copy(to);
      this.camera.up.copy(toUp);
      this.camera.lookAt(c);
      return;
    }
    this.flight = {
      t0: null,
      ms,
      fromPos: this.camera.position.clone(),
      fromTarget: this.controls.target.clone(),
      fromUp: this.camera.up.clone(),
      toPos: to,
      toTarget: c,
      toUp,
    };
  }

  // The viewer's axis views: the whole scene (centre, radius) seen from
  // along +axis (sign 1) or −axis, z up for x and y, y up for z.
  axisView(axis, sign, center, radius) {
    const d = radius * 2;
    const c = new THREE.Vector3(...center);
    const at = { x: [d * sign, 0, 0], y: [0, d * sign, 0], z: [0, 0, d * sign] }[axis];
    this.flight = null;
    this.controls.target.copy(c);
    this.camera.position.copy(c).add(new THREE.Vector3(...at));
    this.camera.up.set(...(axis === "z" ? [0, 1, 0] : [0, 0, 1]));
    this.camera.lookAt(c);
    this.controls.update();
  }

  fly(t) {
    const f = this.flight;
    if (!f) return;
    if (f.t0 === null) f.t0 = t;
    const u = Math.min(1, (t - f.t0) / f.ms);
    const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
    this.camera.position.lerpVectors(f.fromPos, f.toPos, e);
    this.controls.target.lerpVectors(f.fromTarget, f.toTarget, e);
    this.camera.up.lerpVectors(f.fromUp, f.toUp, e).normalize();
    if (u >= 1) this.flight = null;
  }
}

// The viewer's orientation gizmo: X red, Y blue, Z green, turned with the
// camera, in a corner of the view.
function makeGizmo(host) {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setSize(GIZMO_SIZE, GIZMO_SIZE);
  renderer.setPixelRatio(Math.min(globalThis.devicePixelRatio || 1, 2));
  renderer.domElement.className = "gizmo";
  host.appendChild(renderer.domElement);
  const axis = (dir, color, label) => {
    const group = new THREE.Group();
    const mat = new THREE.MeshBasicMaterial({ color });
    const shaft = new THREE.CylinderGeometry(0.03, 0.03, 1, 8);
    shaft.translate(0, 0.5, 0);
    shaft.rotateX(Math.PI / 2);
    const s = new THREE.Mesh(shaft, mat);
    s.lookAt(dir);
    group.add(s);
    const tipGeo = new THREE.ConeGeometry(0.08, 0.2, 8);
    tipGeo.translate(0, 0.1, 0);
    tipGeo.rotateX(Math.PI / 2);
    const tip = new THREE.Mesh(tipGeo, mat);
    tip.position.copy(dir);
    tip.lookAt(dir.clone().multiplyScalar(2));
    group.add(tip);
    const canvas = document.createElement("canvas");
    canvas.width = 64;
    canvas.height = 64;
    const ctx = canvas.getContext?.("2d");
    if (ctx) {
      ctx.font = "bold 48px sans-serif";
      ctx.fillStyle = "#" + new THREE.Color(color).getHexString();
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, 32, 32);
      const sprite = new THREE.Sprite(
        new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(canvas), depthTest: false }),
      );
      sprite.position.copy(dir.clone().multiplyScalar(1.3));
      sprite.scale.set(0.4, 0.4, 1);
      group.add(sprite);
    }
    return group;
  };
  scene.add(axis(new THREE.Vector3(1, 0, 0), 0xff4444, "X"));
  scene.add(axis(new THREE.Vector3(0, 0, 1), 0x44ff44, "Z"));
  scene.add(axis(new THREE.Vector3(0, 1, 0), 0x4488ff, "Y"));
  return {
    render(main) {
      camera.position.set(0, 0, 3.5).applyQuaternion(main.quaternion);
      camera.up.copy(main.up);
      camera.lookAt(0, 0, 0);
      renderer.render(scene, camera);
    },
  };
}

// ── extras ───────────────────────────────────────────────────────────

export function segments(pairs, color, { onTop = true } = {}) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(pairs), 3));
  const m = new THREE.LineBasicMaterial({
    color: new THREE.Color(...color),
    depthTest: !onTop,
    transparent: onTop,
  });
  const l = new THREE.LineSegments(g, m);
  l.renderOrder = onTop ? 10 : 1;
  l.frustumCulled = false;
  return l;
}

export function balls(points, radii, color, opacity = 1) {
  const n = points.length / 3;
  const g = new THREE.IcosahedronGeometry(1, 2);
  const m = new THREE.MeshStandardMaterial({
    color: new THREE.Color(...color),
    roughness: 0.6,
    transparent: opacity < 1,
    opacity,
    depthWrite: opacity >= 1,
  });
  const mesh = new THREE.InstancedMesh(g, m, n);
  const mat = new THREE.Matrix4();
  for (let i = 0; i < n; i++) {
    const r = radii[i];
    mat.makeScale(r, r, r);
    mat.setPosition(points[3 * i], points[3 * i + 1], points[3 * i + 2]);
    mesh.setMatrixAt(i, mat);
  }
  mesh.renderOrder = opacity < 1 ? 3 : 0;
  mesh.frustumCulled = false;
  return mesh;
}

// The ellipsoid world = R · diag(axes) · body + center, body on the unit
// sphere; all in the scene's units.
export function ellipsoid(center, axes, R, color, { solid = false, opacity = 0.45 } = {}) {
  const g = new THREE.SphereGeometry(1, 36, 18);
  // a wireframe, as the viewer draws a fit; solid, a see-through body
  const m = solid
    ? new THREE.MeshPhongMaterial({
        color: new THREE.Color(...color),
        shininess: 30,
        transparent: true,
        opacity,
        depthWrite: false,
      })
    : new THREE.MeshBasicMaterial({
        color: new THREE.Color(...color),
        wireframe: true,
        transparent: true,
        opacity,
      });
  const mesh = new THREE.Mesh(g, m);
  mesh.matrixAutoUpdate = false;
  const [a, b, c] = axes;
  mesh.matrix.set(
    R[0][0] * a, R[0][1] * b, R[0][2] * c, center[0],
    R[1][0] * a, R[1][1] * b, R[1][2] * c, center[1],
    R[2][0] * a, R[2][1] * b, R[2][2] * c, center[2],
    0, 0, 0, 1,
  );
  mesh.renderOrder = 4;
  return mesh;
}

// The ellipsoid's three principal axes (R's columns, each its semi-axis
// long either way), end to end through its centre.
export function principalAxes(center, axes, R, color) {
  const pairs = [];
  for (let i = 0; i < 3; i++) {
    const d = [0, 1, 2].map((k) => R[k][i] * axes[i]);
    pairs.push(...center.map((x, k) => x - d[k]), ...center.map((x, k) => x + d[k]));
  }
  return segments(pairs, color, { onTop: false });
}

export function sphere(center, radius, color, opacity = 0.35) {
  const g = new THREE.SphereGeometry(radius, 32, 16);
  const m = new THREE.MeshStandardMaterial({
    color: new THREE.Color(...color),
    transparent: true,
    opacity,
    depthWrite: false,
    roughness: 0.5,
  });
  const mesh = new THREE.Mesh(g, m);
  mesh.position.set(...center);
  mesh.renderOrder = 3;
  return mesh;
}
