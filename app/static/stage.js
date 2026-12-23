// 유리를 배경에 놓고 자세를 옮긴다. WebGL2가 없으면 까만 바탕으로 둔다. 글은 유리 없이도 모두 읽힌다.
import { glass } from './glass.js';

// 유리의 각도, 자리, 빛. light는 [옮김x, 옮김y, 뒤쪽 빛, 위옆 빛]. shade는 글자가 놓이는 쪽을 어둡게 한다
const POSES = {
  hero: { rot: [-.62, .5, .32], pos: [2.7, 1.5, .9], zoom: 1.5, light: [.35, 0, 1, 1], exp: 2.1, shade: 0 },
  ask: { rot: [-.5, .3, .1], pos: [2.9, 1.3, 1.1], zoom: 1.5, light: [.1, 0, 1, 1], exp: 1.9, shade: 0 },
  out: { rot: [.55, -.75, -.38], pos: [2.8, .55, 1.4], zoom: 1.4, light: [-1.5, .2, .5, .12], exp: 1.5, shade: 1 },
  lit: { rot: [.55, -.75, -.38], pos: [2.8, .55, 1.4], zoom: 1.4, light: [.3, .4, 1.5, 1.2], exp: 2.1, shade: 1 },
  how: { rot: [-.3, .9, .7], pos: [2.4, 2.2, .4], zoom: 1.5, light: [.2, 0, .7, .8], exp: 1.3, shade: 1 },
  gate: { rot: [.55, -.75, -.38], pos: [2.5, .3, 1.2], zoom: 1.4, light: [-.4, .2, 1, 1.2], exp: 2.0, shade: 1 },
  chat: { rot: [-.62, .5, .32], pos: [2.7, 1.7, .9], zoom: 1.5, light: [.3, 0, 1, 1], exp: 1.5, shade: 0 },
};
const SHADES = ['radial-gradient(95% 95% at 0% 100%,#000 34%,#0000 74%)', 'linear-gradient(90deg,#000 26%,#0000 74%)'];
const mix = (a, b, k) => Array.isArray(a) ? a.map((v, i) => v + (b[i] - v) * k) : a + (b - a) * k;
const ease = x => x < .5 ? 8 * x ** 4 : 1 - (-2 * x + 2) ** 4 / 2;

export function stage(box, first, still = matchMedia('(prefers-reduced-motion:reduce)').matches) {
  const canvases = [0, 1].map(() => box.appendChild(document.createElement('canvas'))), shades = SHADES.map(s => { const i = box.appendChild(document.createElement('i')); i.style.background = s; return i; });
  let from = structuredClone(POSES[first]), now = structuredClone(from), to = POSES[first], start = -9, length = 1, left = 90, quality = .7, slow = 0, last = 0, resting = false, g;
  const shade = () => shades.forEach((s, i) => s.classList.toggle('on', i === to.shade));
  shade();
  try { g = glass(...canvases, quality); } catch { return { fly() {} }; }
  const tick = () => {
    const time = performance.now() / 1000, x = Math.min(1, (time - start) / length), k = still ? 1 : ease(Math.max(0, x));
    for (const name in to) now[name] = mix(from[name], to[name], k);
    const d = structuredClone(now), narrow = Math.min(1, box.clientWidth / box.clientHeight / 1.25);
    d.pos[0] *= narrow; d.pos[1] += (1 - narrow) * 1.1;   // 세로로 긴 화면에서는 위로 올린다
    if (!still) { d.rot[0] += Math.sin(time * .21) * .02; d.rot[1] += Math.sin(time * .17) * .025; d.light[0] += Math.sin(time * .13) * .08; }
    g.draw(d, still ? .12 : x < 1 ? .45 : .2);
    if (!still && last && (slow = time - last > .045 ? slow + 1 : Math.max(0, slow - 1)) > 25 && quality > .4) { g.quality(quality -= .15); slow = 0; }   // 느린 컴퓨터에서는 화질을 낮춘다
    last = time;
    if (still && --left <= 0) return;   // 멈춘 유리는 또렷해질 때까지만 그린다
    if (to === POSES.how && x >= 1) { resting = true; return; }   // 글이 유리를 다 가리는 마지막 장면에서는 쉰다
    requestAnimationFrame(tick);
  };
  if (still) addEventListener('resize', () => { if (left <= 0) { left = 90; tick(); } });
  tick();
  return { fly(name, seconds = 2.4) {
    if (to === POSES[name]) return;
    from = structuredClone(now); to = POSES[name]; start = performance.now() / 1000; length = seconds; shade();
    if (resting) { resting = false; last = 0; tick(); }
    if (still && left <= 0) { left = 90; tick(); } else if (still) left = 90;
  } };
}
