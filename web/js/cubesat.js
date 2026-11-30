/*
 * A procedural 1U CubeSat, built from primitives and drawn textures so the page needs no model file.
 * One unit = 100 mm. A 1U CubeSat is 100 x 100 x 113.5 mm (CubeSat Design Specification Rev. 14.1,
 * p. 7 and the revision notes on p. 24), so the body here is 1 x 1.135 x 1, long axis on Y.
 *
 * The page drives it with a few numbers: how far the parts are exploded (0..1), how far the
 * antenna has unfolded (0..1), how far the satellite has turned (radians) and how much of the
 * hero layout is still in effect (0..1). It also reports where a part is on screen, so the HTML
 * callouts can draw leader lines to it.
 */
import * as THREE from '../vendor/three/three.module.js';
import { RoomEnvironment } from '../vendor/three/RoomEnvironment.js';

const H = 1.135; // body height
const INNER = 0.83; // clear width between the rails
const TOP_PLATE_Y = H / 2 - 0.015;
const BOTTOM_PLATE_Y = -(H / 2 - 0.015);
const ROD = 0.37; // standoff position from the centre line
const BASE_YAW = 0.55; // resting turn, so the first view is a corner and not a flat face
const FRAME_UP = 0.7; // how far the rails rise when exploded
const FOV = 30;
const TAN_HALF = Math.tan((FOV * Math.PI) / 360);

export function webglSupported() {
  try {
    return !!document.createElement('canvas').getContext('webgl2');
  } catch {
    return false;
  }
}

function mulberry32(seed) {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* ---------- drawn textures ---------- */

function drawn(renderer, width, height, draw, { repeat = false, srgb = true } = {}) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  draw(canvas.getContext('2d'), width, height);
  const texture = new THREE.CanvasTexture(canvas);
  if (srgb) texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  if (repeat) texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  return texture;
}

/* fine scratches, used as roughness and bump for machined aluminum */
function brushedTexture(renderer) {
  const rand = mulberry32(7);
  return drawn(
    renderer,
    512,
    512,
    (g, w, h) => {
      g.fillStyle = '#8a8a8a';
      g.fillRect(0, 0, w, h);
      for (let i = 0; i < 3200; i++) {
        const shade = 90 + Math.floor(rand() * 110);
        g.strokeStyle = `rgba(${shade},${shade},${shade},0.28)`;
        g.lineWidth = 1;
        const x = rand() * w;
        const y = rand() * h;
        g.beginPath();
        g.moveTo(x, y);
        g.lineTo(x + 20 + rand() * 220, y);
        g.stroke();
      }
    },
    { repeat: true, srgb: false },
  );
}

/* a solar panel: blue cells separated by silver lines, on a dark green board */
function solarTexture(renderer, cols, rows) {
  const w = 128 * cols + 64;
  const h = 128 * rows + 64;
  return drawn(renderer, w, h, (g) => {
    g.fillStyle = '#0c3b2a';
    g.fillRect(0, 0, w, h);
    const margin = 24;
    const gap = 8;
    const cw = (w - margin * 2) / cols;
    const ch = (h - margin * 2) / rows;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const x = margin + c * cw + gap / 2;
        const y = margin + r * ch + gap / 2;
        const gradient = g.createLinearGradient(x, y, x + cw, y + ch);
        gradient.addColorStop(0, '#2457c9');
        gradient.addColorStop(0.55, '#173f9e');
        gradient.addColorStop(1, '#0f2c78');
        g.fillStyle = gradient;
        g.fillRect(x, y, cw - gap, ch - gap);
        g.strokeStyle = 'rgba(235,240,255,0.85)';
        g.lineWidth = 3;
        g.beginPath();
        for (let k = 1; k < 4; k++) {
          const xx = x + ((cw - gap) * k) / 4;
          g.moveTo(xx, y);
          g.lineTo(xx, y + ch - gap);
        }
        g.stroke();
        g.strokeStyle = 'rgba(170,190,240,0.35)';
        g.lineWidth = 1;
        g.beginPath();
        for (let k = 1; k < 14; k++) {
          const yy = y + ((ch - gap) * k) / 14;
          g.moveTo(x, yy);
          g.lineTo(x + cw - gap, yy);
        }
        g.stroke();
      }
    }
    g.fillStyle = '#d9b25a';
    for (const [px, py] of [
      [10, 10],
      [w - 18, 10],
      [10, h - 18],
      [w - 18, h - 18],
    ]) {
      g.fillRect(px, py, 8, 8);
    }
  });
}

/* a circuit board seen from above: traces, pads, silkscreen and the four standoff holes */
function boardTexture(renderer, base, trace, seed) {
  const rand = mulberry32(seed);
  const size = 512;
  return drawn(renderer, size, size, (g) => {
    g.fillStyle = base;
    g.fillRect(0, 0, size, size);
    g.lineCap = 'round';
    g.lineJoin = 'round';
    for (let i = 0; i < 110; i++) {
      g.strokeStyle = trace;
      g.globalAlpha = 0.35 + rand() * 0.3;
      g.lineWidth = 2 + Math.floor(rand() * 3);
      let x = Math.floor(rand() * 32) * 16;
      let y = Math.floor(rand() * 32) * 16;
      g.beginPath();
      g.moveTo(x, y);
      for (let s = 0; s < 2 + Math.floor(rand() * 3); s++) {
        if (rand() < 0.5) x += (Math.floor(rand() * 9) - 4) * 16;
        else y += (Math.floor(rand() * 9) - 4) * 16;
        g.lineTo(x, y);
      }
      g.stroke();
    }
    g.globalAlpha = 1;
    g.fillStyle = '#d9b25a';
    for (let i = 0; i < 160; i++) {
      g.beginPath();
      g.arc(rand() * size, rand() * size, 2.2, 0, Math.PI * 2);
      g.fill();
    }
    g.strokeStyle = 'rgba(255,255,255,0.75)';
    g.fillStyle = 'rgba(255,255,255,0.75)';
    g.lineWidth = 2;
    for (let i = 0; i < 40; i++) {
      const x = 40 + rand() * (size - 80);
      const y = 40 + rand() * (size - 80);
      if (rand() < 0.5) g.strokeRect(x, y, 14 + rand() * 28, 8 + rand() * 14);
      else g.fillRect(x, y, 10 + rand() * 20, 3);
    }
    const hole = (0.5 - ROD / INNER) * size;
    for (const hx of [hole, size - hole]) {
      for (const hy of [hole, size - hole]) {
        g.fillStyle = '#d9b25a';
        g.beginPath();
        g.arc(hx, hy, 15, 0, Math.PI * 2);
        g.fill();
        g.fillStyle = '#05070b';
        g.beginPath();
        g.arc(hx, hy, 8, 0, Math.PI * 2);
        g.fill();
      }
    }
  });
}

/* the side of a pin header: a dark strip with two rows of gold pins */
function headerTexture(renderer) {
  return drawn(renderer, 512, 32, (g, w, h) => {
    g.fillStyle = '#101216';
    g.fillRect(0, 0, w, h);
    g.fillStyle = '#d9b25a';
    for (let i = 0; i < 30; i++) {
      for (const y of [h * 0.3, h * 0.7]) {
        g.beginPath();
        g.arc(10 + i * 16.4, y, 3.2, 0, Math.PI * 2);
        g.fill();
      }
    }
  });
}

/* winding stripes, used as a bump map so a coil reads as wire and not as a smooth ring */
function windingTexture(renderer) {
  return drawn(
    renderer,
    256,
    64,
    (g, w, h) => {
      g.fillStyle = '#808080';
      g.fillRect(0, 0, w, h);
      g.fillStyle = '#d8d8d8';
      for (let i = 0; i < 36; i++) g.fillRect(i * (w / 36), 0, w / 72, h);
    },
    { repeat: true, srgb: false },
  );
}

function flightTagTexture(renderer) {
  return drawn(renderer, 512, 136, (g, w, h) => {
    g.fillStyle = '#d93a26';
    g.fillRect(0, 0, w, h);
    g.fillStyle = '#f4f1ea';
    g.fillRect(0, 0, w, 8);
    g.fillRect(0, h - 8, w, 8);
    const label = 'REMOVE BEFORE FLIGHT';
    let size = 44;
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    do {
      g.font = `700 ${size}px Arial, Helvetica, sans-serif`;
      size -= 2;
    } while (g.measureText(label).width > w - 56 && size > 12);
    g.fillStyle = '#ffffff';
    g.fillText(label, w / 2, h / 2 + 2);
  });
}

/* ---------- the scene ---------- */

export function createCubeSat(canvas) {
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: true,
    powerPreference: 'high-performance',
  });
  renderer.setClearColor(0x000000, 0);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;

  const scene = new THREE.Scene();

  /* studio lighting: the stock room, plus a few bright strips so bevelled metal catches clean highlights */
  const studio = new RoomEnvironment();
  const strip = (width, height, position, brightness, tint = 0xffffff) => {
    const mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(width, height),
      new THREE.MeshBasicMaterial({
        color: new THREE.Color(tint).multiplyScalar(brightness),
        side: THREE.DoubleSide,
      }),
    );
    mesh.position.set(...position);
    mesh.lookAt(0, 0, 0);
    studio.add(mesh);
  };
  strip(3, 0.7, [0, 4.4, 1.5], 2.6);
  strip(0.6, 3, [-4.4, 0.5, 1.5], 3.5);
  strip(0.6, 3, [4.4, 0.5, -1], 3, 0xcfe0ff);
  strip(2.4, 0.6, [0, -1.2, -4.5], 2.5, 0x8fb0ff);
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(studio, 0.02).texture;
  scene.environmentIntensity = 0.75;

  const key = new THREE.DirectionalLight(0xffffff, 2.2);
  key.position.set(4, 7, 5);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.camera.left = key.shadow.camera.bottom = -4.5;
  key.shadow.camera.right = key.shadow.camera.top = 4.5;
  key.shadow.camera.near = 1;
  key.shadow.camera.far = 24;
  key.shadow.bias = -0.0005;
  key.shadow.normalBias = 0.015;
  const rim = new THREE.DirectionalLight(0x5f8fff, 2.4);
  rim.position.set(-6, 2, -5);
  scene.add(key, rim);

  const camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 200);

  /* stars */
  const rand = mulberry32(2026);
  const starCount = 900;
  const starPositions = new Float32Array(starCount * 3);
  const starColors = new Float32Array(starCount * 3);
  for (let i = 0; i < starCount; i++) {
    const radius = 40 + rand() * 40;
    const theta = rand() * Math.PI * 2;
    const phi = Math.acos(2 * rand() - 1);
    starPositions.set(
      [radius * Math.sin(phi) * Math.cos(theta), radius * Math.sin(phi) * Math.sin(theta), radius * Math.cos(phi)],
      i * 3,
    );
    const shade = 0.25 + rand() * 0.75;
    starColors.set([shade * 0.85, shade * 0.9, shade], i * 3);
  }
  const starGeometry = new THREE.BufferGeometry();
  starGeometry.setAttribute('position', new THREE.BufferAttribute(starPositions, 3));
  starGeometry.setAttribute('color', new THREE.BufferAttribute(starColors, 3));
  const starMaterial = new THREE.PointsMaterial({
    size: 1.6,
    sizeAttenuation: false,
    vertexColors: true,
    transparent: true,
    depthWrite: false,
  });
  const stars = new THREE.Points(starGeometry, starMaterial);
  scene.add(stars);

  /* the satellite: root (tilt + placement) > spin (turns about the long axis) > parts */
  const root = new THREE.Group();
  root.rotation.order = 'XYZ';
  const spin = new THREE.Group();
  root.add(spin);
  scene.add(root);

  /* materials */
  const brushed = brushedTexture(renderer);
  const aluminum = new THREE.MeshStandardMaterial({ color: 0xa4acba, metalness: 1, roughness: 0.4 });
  const brushedAluminum = new THREE.MeshStandardMaterial({
    color: 0xb2b9c6,
    metalness: 1,
    roughness: 0.5,
    roughnessMap: brushed,
    bumpMap: brushed,
    bumpScale: 0.3,
  });
  const darkAluminum = new THREE.MeshStandardMaterial({ color: 0x59606e, metalness: 1, roughness: 0.4 });
  const steel = new THREE.MeshStandardMaterial({ color: 0x9aa1ad, metalness: 1, roughness: 0.28 });
  const goldMaterial = new THREE.MeshStandardMaterial({ color: 0xd9aa4a, metalness: 1, roughness: 0.3 });
  const plastic = new THREE.MeshStandardMaterial({ color: 0x14171d, metalness: 0.1, roughness: 0.55 });
  const chipMaterial = new THREE.MeshStandardMaterial({ color: 0x15181e, metalness: 0.2, roughness: 0.38 });
  const redMaterial = new THREE.MeshStandardMaterial({ color: 0xe5412d, metalness: 0.2, roughness: 0.5 });
  const copperMaterial = new THREE.MeshStandardMaterial({
    color: 0xc98a3c,
    metalness: 1,
    roughness: 0.34,
    bumpMap: windingTexture(renderer),
    bumpScale: 1.4,
  });
  const cellMaterial = new THREE.MeshStandardMaterial({ color: 0x2457c9, metalness: 0.35, roughness: 0.4 });
  const tagMaterial = new THREE.MeshStandardMaterial({
    map: flightTagTexture(renderer),
    side: THREE.DoubleSide,
    roughness: 0.7,
  });
  const glassFinish = { metalness: 0.15, roughness: 0.4, clearcoat: 0.45, clearcoatRoughness: 0.18 };
  const solarSide = new THREE.MeshPhysicalMaterial({ map: solarTexture(renderer, 2, 3), ...glassFinish });
  const solarTop = new THREE.MeshPhysicalMaterial({ map: solarTexture(renderer, 3, 3), ...glassFinish });
  const panelBack = new THREE.MeshStandardMaterial({
    map: boardTexture(renderer, '#14402f', '#6fbf95', 53),
    roughness: 0.55,
    metalness: 0.1,
  });
  const headerMaterials = [
    plastic,
    plastic,
    new THREE.MeshStandardMaterial({ map: headerTexture(renderer), roughness: 0.5 }),
    plastic,
    plastic,
    plastic,
  ];

  const explodables = [];
  const anchors = {};

  /* every moving part has a place when assembled (a) and one when exploded (b) */
  function place(object, assembled, exploded = assembled) {
    object.position.copy(assembled);
    spin.add(object);
    const entry = { object, a: assembled.clone(), b: exploded.clone() };
    explodables.push(entry);
    return entry;
  }
  function anchor(id, parent, x, y, z) {
    const point = new THREE.Object3D();
    point.position.set(x, y, z);
    parent.add(point);
    anchors[id] = point;
  }
  const at = (x, y, z) => new THREE.Vector3(x, y, z);

  /* ----- rails: four L-section posts, one of which carries the remove-before-flight pin ----- */
  const railGeometry = (() => {
    const w = 0.085;
    const t = 0.03;
    const shape = new THREE.Shape();
    shape.moveTo(0, 0);
    shape.lineTo(w, 0);
    shape.lineTo(w, t);
    shape.lineTo(t, t);
    shape.lineTo(t, w);
    shape.lineTo(0, w);
    shape.closePath();
    const geometry = new THREE.ExtrudeGeometry(shape, {
      depth: H - 0.008,
      bevelEnabled: true,
      bevelThickness: 0.004,
      bevelSize: 0.004,
      bevelSegments: 2,
    });
    geometry.rotateX(-Math.PI / 2); // legs now run along +x and -z; the corner is at the origin
    geometry.translate(0, -H / 2 + 0.004, 0);
    return geometry;
  })();

  // two cross bars along the top of the open faces
  const frameBars = new THREE.Group();
  [1, -1].forEach((side) => {
    const bar = new THREE.Mesh(new THREE.BoxGeometry(INNER, 0.04, 0.03), aluminum);
    bar.position.set(0, H / 2 - 0.05, side * 0.485);
    frameBars.add(bar);
  });
  place(frameBars, at(0, 0, 0), at(0, FRAME_UP, 0));

  [
    [1, 1],
    [-1, 1],
    [-1, -1],
    [1, -1],
  ].forEach(([sx, sz], index) => {
    const post = new THREE.Group();
    const bar = new THREE.Mesh(railGeometry, aluminum);
    bar.scale.set(-sx, 1, sz); // turn the legs to face the inside of the cube
    post.add(bar);
    place(post, at(sx * 0.5, 0, sz * 0.5), at(sx * 0.5, FRAME_UP, sz * 0.5));
    if (index === 1) anchor('rails', post, 0, -0.1, 0);
    if (index === 0) {
      // the pin sticks out 6.5 mm (0.065 units), the most CDS 2.3.5.2 allows
      const y = H / 2 - 0.26;
      const pin = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.065, 16), redMaterial);
      pin.rotation.z = Math.PI / 2;
      pin.position.set(0.0325, y, -0.0425);
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.05, 0.012, 10, 24), redMaterial);
      ring.rotation.y = Math.PI / 2;
      ring.position.set(0.07, y, -0.0425);
      const tagGeometry = new THREE.PlaneGeometry(0.56, 0.15, 14, 1);
      const positions = tagGeometry.attributes.position;
      for (let i = 0; i < positions.count; i++) {
        const u = (positions.getX(i) + 0.28) / 0.56;
        positions.setZ(i, 0.03 * Math.sin(u * Math.PI * 1.6));
      }
      tagGeometry.computeVertexNormals();
      const tag = new THREE.Mesh(tagGeometry, tagMaterial);
      tag.position.set(0.1 + 0.28, y, -0.0425);
      post.add(pin, ring, tag);
      anchor('rbf', post, 0.38, y, -0.0425);
    }
  });

  /* ----- top plate: solar cells with a round opening for the camera, four screws, the antenna ----- */
  const topPlateGeometry = (() => {
    const half = INNER / 2;
    const shape = new THREE.Shape();
    shape.moveTo(-half, -half);
    shape.lineTo(half, -half);
    shape.lineTo(half, half);
    shape.lineTo(-half, half);
    shape.closePath();
    const hole = new THREE.Path();
    hole.absarc(0, 0, 0.15, 0, Math.PI * 2, true);
    shape.holes.push(hole);
    const geometry = new THREE.ExtrudeGeometry(shape, {
      depth: 0.03,
      bevelEnabled: true,
      bevelThickness: 0.003,
      bevelSize: 0.003,
      bevelSegments: 1,
      curveSegments: 40,
    });
    const uv = geometry.attributes.uv;
    const pos = geometry.attributes.position;
    for (let i = 0; i < uv.count; i++) uv.setXY(i, pos.getX(i) / INNER + 0.5, pos.getY(i) / INNER + 0.5);
    geometry.rotateX(-Math.PI / 2);
    return geometry;
  })();
  const topPlate = new THREE.Mesh(topPlateGeometry, [solarTop, aluminum]);
  topPlate.position.y = -0.015;
  const topGroup = new THREE.Group();
  topGroup.add(topPlate);
  [
    [0.37, 0.37],
    [-0.37, 0.37],
    [-0.37, -0.37],
    [0.37, -0.37],
  ].forEach(([x, z]) => {
    const screw = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.014, 6), darkAluminum);
    screw.position.set(x, 0.022, z);
    topGroup.add(screw);
  });

  /* the antenna: a spool housing, and a flat gold tape that unrolls from it */
  const housing = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 0.04, 24), plastic);
  housing.position.set(0.3, 0.03, -0.3);
  topGroup.add(housing);
  const antennaPivot = new THREE.Group();
  antennaPivot.position.set(0.3, 0.05, -0.3);
  antennaPivot.rotation.set(0.45, 0, -0.8);
  const tapeGeometry = new THREE.BoxGeometry(0.05, 1, 0.006);
  tapeGeometry.translate(0, 0.5, 0);
  const tape = new THREE.Mesh(
    tapeGeometry,
    new THREE.MeshStandardMaterial({ color: 0xc89a3e, metalness: 1, roughness: 0.32 }),
  );
  antennaPivot.add(tape);
  topGroup.add(antennaPivot);
  const tapeTip = new THREE.Object3D();
  tapeTip.position.set(0, 1, 0);
  tape.add(tapeTip);
  anchors.panels = tapeTip; // the "solar panels and deployables" callout points at the antenna tip
  place(topGroup, at(0, TOP_PLATE_Y, 0), at(0, TOP_PLATE_Y + FRAME_UP + 0.42, 0));

  /* ----- solar panels on two opposite faces; they slide out sideways ----- */
  [1, -1].forEach((side) => {
    const materials = [darkAluminum, darkAluminum, darkAluminum, darkAluminum, darkAluminum, darkAluminum];
    materials[side === 1 ? 0 : 1] = solarSide;
    materials[side === 1 ? 1 : 0] = panelBack;
    const panel = new THREE.Mesh(new THREE.BoxGeometry(0.03, H - 0.1, INNER), materials);
    place(panel, at(side * 0.485, 0, 0), at(side * 1.15, FRAME_UP, 0));
  });

  /* ----- circuit boards ----- */
  const spacerGeometry = new THREE.CylinderGeometry(0.021, 0.021, 0.03, 12);
  const nutGeometry = new THREE.CylinderGeometry(0.03, 0.03, 0.025, 6);

  function makeBoard(baseColor, traceColor, seed, edgeColor) {
    const group = new THREE.Group();
    const edge = new THREE.MeshStandardMaterial({ color: edgeColor, roughness: 0.6 });
    const topFace = new THREE.MeshStandardMaterial({
      map: boardTexture(renderer, baseColor, traceColor, seed),
      roughness: 0.5,
      metalness: 0.1,
    });
    const body = new THREE.Mesh(new THREE.BoxGeometry(INNER, 0.016, INNER), [edge, edge, topFace, edge, edge, edge]);
    group.add(body);
    for (const x of [-ROD, ROD]) {
      for (const z of [-ROD, ROD]) {
        const spacer = new THREE.Mesh(spacerGeometry, aluminum);
        spacer.position.set(x, -0.023, z);
        group.add(spacer);
      }
    }
    return group;
  }
  const addChip = (board, x, z, w, d, h = 0.035, material = chipMaterial) => {
    const chip = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), material);
    chip.position.set(x, 0.008 + h / 2, z);
    board.add(chip);
    return chip;
  };
  const addHeader = (board, z, length = 0.74) => {
    const header = new THREE.Mesh(new THREE.BoxGeometry(length, 0.045, 0.055), headerMaterials);
    header.position.set(0, 0.03, z);
    board.add(header);
  };
  const addCap = (board, x, z, radius = 0.03, height = 0.06) => {
    const can = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, height, 18), darkAluminum);
    can.position.set(x, 0.008 + height / 2, z);
    const lid = new THREE.Mesh(new THREE.CylinderGeometry(radius * 0.82, radius * 0.82, 0.004, 18), steel);
    lid.position.y = height / 2;
    can.add(lid);
    board.add(can);
  };

  // payload board: a camera on a blue board
  const payload = makeBoard('#1b4aa6', '#7fa4ff', 11, 0x14306e);
  addHeader(payload, -0.33);
  addChip(payload, -0.25, 0.22, 0.2, 0.2, 0.05);
  addChip(payload, 0.27, 0.25, 0.12, 0.09, 0.03);
  const camera3d = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.06, 0.24), plastic);
  camera3d.position.set(0, 0.04, 0);
  const barrel = new THREE.Mesh(new THREE.CylinderGeometry(0.095, 0.095, 0.1, 32), darkAluminum);
  barrel.position.y = 0.075;
  const glass = new THREE.Mesh(
    new THREE.CylinderGeometry(0.07, 0.07, 0.01, 32),
    new THREE.MeshStandardMaterial({ color: 0x1a2a6a, metalness: 0.8, roughness: 0.05 }),
  );
  glass.position.y = 0.128;
  camera3d.add(barrel, glass);
  payload.add(camera3d);
  for (const x of [-ROD, ROD]) {
    for (const z of [-ROD, ROD]) {
      const nut = new THREE.Mesh(nutGeometry, steel);
      nut.position.set(x, 0.02, z);
      payload.add(nut);
    }
  }
  const payloadEntry = place(payload, at(0, 0.38, 0), at(0, -0.25, 0));

  // radio board
  const radio = makeBoard('#1d5c3d', '#8fd0a8', 23, 0x103a27);
  addHeader(radio, 0.33);
  addChip(radio, -0.12, -0.12, 0.3, 0.24, 0.07, steel);
  addChip(radio, 0.2, 0.12, 0.14, 0.14, 0.035);
  addChip(radio, -0.22, 0.2, 0.1, 0.07, 0.03);
  addCap(radio, 0.28, -0.22, 0.03, 0.05);
  addCap(radio, 0.2, -0.28, 0.025, 0.045);
  const sma = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.028, 0.1, 16), goldMaterial);
  sma.rotation.z = Math.PI / 2;
  sma.position.set(-0.43, 0.04, -0.05);
  radio.add(sma);
  place(radio, at(0, 0.24, 0), at(0, -0.62, 0));
  anchor('stack', radio, -0.3, 0.012, 0.415);

  // computer board
  const computer = makeBoard('#1d5c3d', '#8fd0a8', 37, 0x103a27);
  addHeader(computer, -0.33);
  addChip(computer, 0, 0, 0.24, 0.24, 0.045);
  addChip(computer, 0.27, 0.15, 0.12, 0.12, 0.035);
  addChip(computer, -0.27, 0.18, 0.1, 0.16, 0.03);
  addChip(computer, 0.2, -0.2, 0.07, 0.07, 0.03, steel);
  for (const x of [-0.25, -0.15, 0.1, 0.2]) addCap(computer, x, 0.3, 0.02, 0.03);
  place(computer, at(0, 0.1, 0), at(0, -0.99, 0));

  // power board with three gold coils
  const power = makeBoard('#262b36', '#7886a2', 41, 0x151922);
  addHeader(power, 0.33);
  [-0.24, 0, 0.24].forEach((x) => {
    const coil = new THREE.Mesh(new THREE.TorusGeometry(0.075, 0.034, 16, 36), copperMaterial);
    coil.rotation.x = Math.PI / 2;
    coil.position.set(x, 0.045, -0.12);
    power.add(coil);
  });
  addChip(power, -0.15, 0.15, 0.2, 0.16, 0.035, steel);
  addChip(power, 0.2, 0.15, 0.14, 0.1, 0.03);
  addCap(power, 0.3, -0.3, 0.035, 0.06);
  addCap(power, -0.3, -0.3, 0.035, 0.06);
  place(power, at(0, -0.08, 0), at(0, -1.36, 0));

  // battery pack: two cells in a holder
  const battery = new THREE.Group();
  [-0.11, 0.11].forEach((z) => {
    const cell = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.09, 0.6, 32), cellMaterial);
    cell.rotation.z = Math.PI / 2;
    cell.position.set(0, 0, z);
    battery.add(cell);
    for (const x of [-0.305, 0.305]) {
      const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 0.012, 20), steel);
      cap.rotation.z = Math.PI / 2;
      cap.position.set(x, 0, z);
      battery.add(cap);
    }
  });
  [-0.32, 0.32].forEach((x) => {
    const holder = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.2, 0.4), plastic);
    holder.position.set(x, 0, 0);
    battery.add(holder);
  });
  const tray = new THREE.Mesh(new THREE.BoxGeometry(0.66, 0.025, 0.4), plastic);
  tray.position.y = -0.1;
  battery.add(tray);
  place(battery, at(0, -0.29, 0), at(0, -1.75, 0));
  anchor('battery', battery, -0.15, 0.0, 0.2);

  /* ----- bottom plate: the -Z end face, two deployment switches and two separation pads (CDS Fig. 5) ----- */
  const bottomPlate = new THREE.Group();
  bottomPlate.add(new THREE.Mesh(new THREE.BoxGeometry(INNER, 0.03, INNER), brushedAluminum));
  [
    [ROD, ROD, true],
    [-ROD, -ROD, true],
    [-ROD, ROD, false],
    [ROD, -ROD, false],
  ].forEach(([x, z, isSwitch], index) => {
    const base = new THREE.Mesh(nutGeometry, steel);
    base.position.set(x, -0.025, z);
    bottomPlate.add(base);
    if (isSwitch) {
      const body = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.036, 0.04, 20), plastic);
      body.position.set(x, -0.06, z);
      const plunger = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 0.05, 16), redMaterial);
      plunger.position.set(x, -0.1, z);
      bottomPlate.add(body, plunger);
      if (index === 0) anchor('switch', bottomPlate, x, -0.13, z);
    } else {
      const pad = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.03, 20), darkAluminum);
      pad.position.set(x, -0.055, z);
      bottomPlate.add(pad);
    }
  });
  const baseEntry = place(bottomPlate, at(0, BOTTOM_PLATE_Y, 0), at(0, -2.3, 0));

  /* four threaded rods hold the stack; they stretch from the bottom plate up to the top board */
  const rodGeometry = new THREE.CylinderGeometry(0.013, 0.013, 1, 10);
  const rods = [];
  for (const x of [-ROD, ROD]) {
    for (const z of [-ROD, ROD]) {
      const rod = new THREE.Mesh(rodGeometry, steel);
      spin.add(rod);
      rods.push({ mesh: rod, x, z });
    }
  }

  root.traverse((object) => {
    if (object.isMesh) {
      object.castShadow = true;
      object.receiveShadow = true;
    }
  });

  /* ----- layout: where the satellite sits and how far the camera backs off, per screen shape ----- */
  const layout = { tiltA: -0.55, tiltE: -0.2, lean: 0.48, zA: 7.6, zE: 10.8, heroX: 0.56, heroY: 0, stageY: 0, tape: 1.15 };

  function computeLayout(aspect) {
    const narrow = aspect < 0.95;
    layout.tiltA = narrow ? -0.35 : -0.55;
    layout.tiltE = narrow ? -0.12 : -0.2;
    layout.lean = narrow ? 0.36 : 0.48;
    layout.heroX = narrow ? -0.12 : 0.56;
    layout.tape = narrow ? 0.75 : 1.15;
    layout.heroY = narrow ? -0.56 : -0.02;
    layout.stageY = narrow ? 0.2 : 0;
    const frame = (halfHeight, halfWidth, widthShare, heightShare) =>
      Math.max(halfHeight / (TAN_HALF * heightShare), halfWidth / (TAN_HALF * aspect * widthShare));
    layout.zA = frame(0.98, 0.98, narrow ? 0.78 : 0.3, narrow ? 0.36 : 0.62);
    layout.zE = frame(2.55, 1.35, narrow ? 0.95 : 0.42, narrow ? 0.76 : 0.9);
  }

  function resize() {
    const width = canvas.clientWidth || window.innerWidth;
    const height = canvas.clientHeight || window.innerHeight;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    renderer.setPixelRatio(ratio);
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    starMaterial.size = 1.6 * ratio;
    computeLayout(camera.aspect);
  }

  const { lerp, smoothstep } = THREE.MathUtils;

  function update({ explode = 0, deploy = 0, yaw = 0, heroMix = 0, drift = 0 }) {
    for (const part of explodables) part.object.position.lerpVectors(part.a, part.b, explode);

    const yTop = payloadEntry.object.position.y + 0.02;
    const yBottom = baseEntry.object.position.y + 0.015;
    for (const rod of rods) {
      rod.mesh.scale.y = yTop - yBottom;
      rod.mesh.position.set(rod.x, (yTop + yBottom) / 2, rod.z);
    }

    tape.scale.y = Math.max(0.001, smoothstep(deploy, 0, 1) * layout.tape);
    tape.visible = deploy > 0.001;

    spin.rotation.y = BASE_YAW + yaw;
    root.rotation.set(lerp(layout.lean, layout.lean * 0.85, explode), 0, lerp(layout.tiltA, layout.tiltE, explode));
    const z = lerp(layout.zA, layout.zE, explode);
    camera.position.set(0, 0, z);
    const halfH = z * TAN_HALF;
    const halfW = halfH * camera.aspect;
    root.position.x = layout.heroX * heroMix * halfW;
    root.position.y = lerp(layout.stageY, layout.heroY, heroMix) * halfH;
    stars.rotation.set(drift * 0.35, drift, 0);
  }

  function render() {
    renderer.render(scene, camera);
  }

  const probe = new THREE.Vector3();
  function screenPoint(id) {
    const target = anchors[id];
    if (!target) return null;
    target.getWorldPosition(probe);
    probe.project(camera);
    return {
      x: (probe.x * 0.5 + 0.5) * canvas.clientWidth,
      y: (-probe.y * 0.5 + 0.5) * canvas.clientHeight,
    };
  }

  resize();
  return { resize, update, render, screenPoint };
}
