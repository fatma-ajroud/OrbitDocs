/*
 * Landing page behaviour: scroll drives the CubeSat, the callouts and their leader lines.
 * If WebGL is missing or the scene fails to start, the page stays in its plain static layout
 * (the callouts become an ordinary list), so nothing is lost but the animation.
 */
import { webglSupported, createCubeSat } from './cubesat.js';

const $ = (selector, parent = document) => parent.querySelector(selector);
const $$ = (selector, parent = document) => [...parent.querySelectorAll(selector)];
const clamp = (value, low = 0, high = 1) => Math.min(high, Math.max(low, value));
const smooth = (from, to, value) => {
  const t = clamp((value - from) / (to - from));
  return t * t * (3 - 2 * t);
};

const root = document.documentElement;
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const narrow = matchMedia('(max-width: 820px)');

/* ---------- placeholders for pages that do not exist yet ---------- */

const toast = $('#toast');
let toastTimer;
function say(message) {
  toast.textContent = message;
  toast.classList.add('on');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('on'), 3800);
}
$$('[data-soon]').forEach((element) =>
  element.addEventListener('click', (event) => {
    event.preventDefault();
    say("The question page isn't built yet. Only this landing page exists so far.");
  }),
);

/* ---------- header and dot navigation ---------- */

const bar = $('#bar');
const how = $('#how');
function updateBar() {
  bar.classList.toggle('solid', how.getBoundingClientRect().top < 72);
}
addEventListener('scroll', updateBar, { passive: true });
updateBar();

const dotLinks = $$('#dots a');
const sections = ['top', 'anatomy', 'how', 'library'].map((id) => document.getElementById(id));
const observer = new IntersectionObserver(
  (entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      dotLinks.forEach((link) =>
        link.setAttribute('aria-current', String(link.getAttribute('href') === `#${entry.target.id}`)),
      );
    }
  },
  { rootMargin: '-45% 0px -45% 0px' },
);
sections.forEach((section) => observer.observe(section));

/* ---------- the scene ---------- */

function startScene() {
  const canvas = $('#stage');
  if (!webglSupported()) return;

  let cube;
  try {
    cube = createCubeSat(canvas);
  } catch (error) {
    console.warn('OrbitDocs: the 3D scene could not start, so the static layout is shown.', error);
    return;
  }

  root.classList.add('scene');
  cube.resize();

  const anatomy = $('#anatomy');
  const stage = $('#anatomy-stage');
  const svg = $('#leaders');
  const hint = $('#hint');
  const head = $('.stage-head');
  const svgNS = 'http://www.w3.org/2000/svg';

  const callouts = $$('.callout').map((element) => {
    const path = document.createElementNS(svgNS, 'path');
    const dot = document.createElementNS(svgNS, 'circle');
    dot.setAttribute('r', '4');
    svg.append(path, dot);
    return {
      element,
      part: element.dataset.part,
      side: element.dataset.side,
      start: Number(element.dataset.start),
      path,
      dot,
    };
  });

  let target = 0; // where the scroll says we are in the take-apart (0..1)
  let shown = 0; // the eased value actually drawn
  let heroMix = 1; // 1 at the very top of the page, 0 once the hero has scrolled away
  let onScreen = true;
  let idleYaw = 0;
  let running = false;
  let lastTime = 0;

  function readScroll() {
    const box = anatomy.getBoundingClientRect();
    const span = box.height - innerHeight;
    target = span > 0 ? clamp(-box.top / span) : 0;
    heroMix = clamp(1 - scrollY / (innerHeight * 0.85));
    onScreen = box.bottom > 0;
    return box;
  }

  // however far the hero has spun, ease to the same turn once the take-apart starts,
  // so the parts always separate in a view where none of them hides another
  const SETTLED_TURN = -1.35;
  function settledYaw(amount) {
    const spun = Math.atan2(Math.sin(idleYaw), Math.cos(idleYaw));
    const way = Math.atan2(Math.sin(SETTLED_TURN - spun), Math.cos(SETTLED_TURN - spun));
    return spun + way * amount;
  }

  function draw(box) {
    const ease = smooth(0.04, 0.58, shown);
    cube.update({
      explode: ease,
      deploy: smooth(0.5, 0.85, shown),
      yaw: settledYaw(smooth(0, 0.14, shown)) + shown * 0.7,
      heroMix,
      drift: scrollY * 0.00012,
    });
    cube.render();

    // once the track ends, the stage scrolls away with the page; carry the canvas with it
    canvas.style.transform = `translate3d(0, ${Math.min(0, box.bottom - innerHeight)}px, 0)`;
    hint.classList.toggle('gone', shown > 0.03);
    head.classList.toggle('gone', shown > 0.12);

    const stageBox = stage.getBoundingClientRect();
    const canvasBox = canvas.getBoundingClientRect();
    svg.setAttribute('viewBox', `0 0 ${stageBox.width} ${stageBox.height}`);

    // on a phone only the most recent callout shows, as a card
    let current = -1;
    callouts.forEach((callout, index) => {
      if (callout.start <= shown) current = index;
    });

    callouts.forEach((callout, index) => {
      const active = narrow.matches ? index === current : callout.start <= shown;
      callout.element.classList.toggle('is-on', active);

      callout.path.style.opacity = active ? '1' : '0';
      callout.dot.style.opacity = active ? '1' : '0';
      if (!active) return;

      const point = cube.screenPoint(callout.part);
      if (!point) return;
      const rect = callout.element.getBoundingClientRect();
      const px = point.x + canvasBox.left - stageBox.left;
      const py = point.y + canvasBox.top - stageBox.top;
      if (narrow.matches) {
        // phone: the card sits under the satellite, so the line runs straight up from its top edge
        const ax = clamp(px, rect.left - stageBox.left + 18, rect.right - stageBox.left - 18);
        const ay = rect.top - stageBox.top;
        callout.path.setAttribute('d', `M${ax},${ay} L${px},${py}`);
      } else {
        const ax = (callout.side === 'left' ? rect.right + 10 : rect.left - 10) - stageBox.left;
        const ay = rect.top + 15 - stageBox.top;
        const bx = ax + (Math.sign(px - ax) || 1) * Math.min(56, Math.abs(px - ax) * 0.5);
        callout.path.setAttribute('d', `M${ax},${ay} L${bx},${ay} L${px},${py}`);
      }
      const length = callout.path.getTotalLength();
      const reveal = reduced.matches ? 1 : smooth(0, 1, (shown - callout.start) / 0.06);
      callout.path.style.strokeDasharray = String(length);
      callout.path.style.strokeDashoffset = String(length * (1 - reveal));
      callout.dot.setAttribute('cx', String(px));
      callout.dot.setAttribute('cy', String(py));
      callout.dot.style.opacity = reveal > 0.9 ? '1' : '0';
    });
  }

  function tick(now) {
    const dt = Math.min(0.05, (now - lastTime) / 1000);
    lastTime = now;
    const box = readScroll();

    shown = reduced.matches ? target : shown + (target - shown) * (1 - Math.exp(-dt * 7));
    if (Math.abs(target - shown) < 0.0004) shown = target;

    const idling = !reduced.matches && heroMix > 0.02 && shown < 0.001;
    if (idling) idleYaw += dt * 0.2;

    if (onScreen) draw(box);

    if (onScreen && (shown !== target || idling)) {
      requestAnimationFrame(tick);
    } else {
      running = false;
    }
  }

  function wake() {
    if (running) return;
    running = true;
    lastTime = performance.now();
    requestAnimationFrame(tick);
  }

  addEventListener('scroll', wake, { passive: true });
  addEventListener('resize', () => {
    cube.resize();
    wake();
  });
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) wake();
  });
  reduced.addEventListener('change', wake);

  // first frame, then fade the canvas in
  readScroll();
  shown = target;
  wake();
  requestAnimationFrame(() => requestAnimationFrame(() => root.classList.add('ready')));
}

startScene();
