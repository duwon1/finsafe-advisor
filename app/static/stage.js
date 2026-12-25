// 기계를 배경에 놓고 쉬지 않고 돌린다. 장면이 바뀌면 눈과 빛만 옮겨 가고, 도는 것은 끊기지 않는다. WebGL2가 없으면 까만 바탕으로 둔다. 글은 기계 없이도 모두 읽힌다.
import { machine } from './machine.js';
import { POSES, PHONE, SHADES } from './poses.js';
import { WAY, WAY_PHONE, BEAT } from './way.js';
import { REST, soft as smooth, angles, light } from './loop.js';
import { now as clock } from './clock.js';

const mix = (a, b, k) => Array.isArray(a) ? a.map((v, i) => v + (b[i] - v) * k) : a + (b - a) * k;
export function stage(box, first, still = matchMedia('(prefers-reduced-motion:reduce)').matches, quality = .7) {
  const canvas = box.appendChild(document.createElement('canvas'));
  const phone = matchMedia('(max-aspect-ratio:1/1)');   // style.css가 휴대폰 배치로 바꾸는 것과 같은 조건
  const place = name => { const { shade, ...p } = { pace: .065, roll: 0, pan: [0, 0], ...POSES[name], ...(phone.matches ? PHONE[name] : null) }; return { ...p, dim: [+(shade === 0), +(shade === 1)] }; };   // dim: 두 그늘의 세기
  quality = Math.min(1, quality * (phone.matches ? 1.1 : 1.2));   // 휴대폰은 시계가 화면을 다 채우므로 그리는 점을 줄인다
  const COUNT = 40, LENS = .02, waiting = [], filming = () => window.__t !== undefined;
  let aim = first, from = place(first), now = structuredClone(from), to = place(first), start = 0, length = 1, born = clock(), calm = 0, last = -1, next = 0, slow = 0, resting = false, stopped = false, posing = false, seen = true, away = Infinity, riding = false, m;   // riding: 첫 장면의 길 위에서 떠나는 중
  const pointer = { x: 0, y: 0, px: 0, py: 0 };   // 마우스를 옮기면 눈이 무겁게 따라 움직인다
  const done = () => { for (const ok of waiting.splice(0)) ok(); };
  // 찍는 스크립트가 쓴다. loop: 한 바퀴의 초. aim: 지금 보는 장면. settle: 다 옮기면 끝난다(도는 것은 계속된다). frame: 지금 시계의 모습을 또렷한 한 장으로 그린다
  window.__hero = { loop: WAY.length * BEAT, aim: () => aim, settle: () => { posing = true; return new Promise(ok => m === null || resting || stopped ? ok() : waiting.push(ok)); }, frame: async () => { await ready; if (!m) return; const time = clock(); pose(time); m.reset(); for (let i = 0; i < 6; i++) m.draw(view(time), undefined, LENS); m.wait(); last = time; for (let i = 0; i < 2; i++) await new Promise(requestAnimationFrame); } };

  // 첫 장면의 카메라: 정해 둔 구도들을 멈추지 않는 매끄러운 곡선으로 잇는다(주기적인 캣멀롬 곡선). 한 바퀴(BEAT초 × 구도 수)마다 처음과 같다
  const bend = (a, b, c, d, q) => Array.isArray(b) ? b.map((_, i) => bend(a[i], b[i], c[i], d[i], q)) : b + .5 * q * (c - a + q * (2 * a - 5 * b + 4 * c - d + q * (3 * (b - c) + d - a)));
  function ride(time, base) {
    const way = phone.matches ? WAY_PHONE : WAY, n = way.length, u = (time / BEAT % n + n) % n, i = Math.floor(u), key = j => way[(i + j + n) % n], out = { ...base };
    for (const name in way[0]) out[name] = bend(key(-1)[name], key(0)[name], key(1)[name], key(2)[name], u - i); return out;
  }
  const HEAD = () => phone.matches ? 4.5 : 2.5;   // 한 바퀴의 몇 초째부터 시작하나. 열자마자 등이 이미 들어와 있다
  function pose(time) {   // 지금 때의 자세를 now에 채운다. 다 옮겼으면 true
    const x = still ? 1 : Math.min(1, Math.max(0, (time - start) / length)), k = smooth(x), goal = aim === 'hero' && !still ? ride(time + HEAD(), to) : to, past = riding && x < 1 ? ride(time + HEAD(), place('hero')) : from;
    for (const name in goal) now[name] = mix(past[name], goal[name], k);
    const at = still ? REST + now.rest : time + HEAD(); now.ring = angles(at); now.light = light(at, now.pace); return x >= 1;
  }
  const dawn = time => filming() ? 1 : smooth((time - born) / 1.2 + .1);   // 처음 열릴 때 어둠에서 떠오른다. 영상을 찍을 때는 뺀다
  function view(time) {   // 화면 모양에 맞춘 눈
    const wide = box.clientWidth / Math.max(1, box.clientHeight), s = { ...now, eye: [...now.eye], at: [...now.at], veil: phone.matches ? SHADES.phone : SHADES.desk };
    if (!phone.matches && wide < 1.35) { const n = Math.max(0, (1.35 - wide) / .9); s.at[0] = mix(s.at[0], .12, Math.min(1, n * 1.6)); s.f *= 1 - .12 * Math.min(1, n); }
    if (!still) { s.eye[1] -= pointer.x * .30; s.eye[2] += pointer.y * .22; s.exp *= dawn(time); }
    // 넓은 빛은 지나가는 등이 그 자리에서 열린 것이다. 그래서 자리도 등을 따라간다. 등의 세기는 장면마다 다르다
    const l = s.light, { open, lamp } = l; s.fill *= Math.max(.32, open * open); s.key = now.key * (1 - (1 - open) ** 2); s.sky += (lamp[0] - s.lamp) * .35 * open; s.lamp = lamp[0];
    s.light = { ...l, rest: [l.rest[0], l.rest[1] * now.key], lamp: lamp.map((v, i) => i ? v * now.key : v) };
    return s;
  }
  function tick() {
    if (stopped) return;
    const time = clock();
    if (lost) { requestAnimationFrame(tick); return; }
    if (!still && (time === last || time < next || !seen || time > away)) { if (time === last) done(); requestAnimationFrame(tick); return; }   // 1초에 40장까지만 그린다. 시계가 멈춰 있거나 화면 밖이거나 글에 자리를 내준 동안이면 그리지 않는다
    next = Math.max(next + (phone.matches ? .033 : .025), time);   // 휴대폰은 30장까지
    const dt = Math.min(.1, Math.max(0, time - last)), q = 1 - Math.exp(-dt * 1.8), arrived = pose(time);
    pointer.x += (pointer.px - pointer.x) * q; pointer.y += (pointer.py - pointer.y) * q; calm++;
    if (still) m.draw(view(time), undefined, LENS); else m.draw(view(time), .75); m.wait();
    if (!still && !posing && last > 0 && (slow = time - last > .045 ? slow + 1 : Math.max(0, slow - 1)) > 25 && quality > .45) { m.quality(quality -= .15); slow = 0; }   // 느린 컴퓨터에서는 화질을 낮춘다
    last = time;
    if (still && calm >= COUNT) { stopped = true; done(); box.dispatchEvent(new Event('rest')); return; }   // 멈춘 모습은 또렷해질 때까지만 그린다
    if (!still && aim === 'how' && arrived) { resting = true; done(); return; }   // 글이 화면을 다 덮는 장면에서는 쉰다. 돌아오면 시계가 제자리를 알려 준다
    if (!still && arrived && dawn(time) === 1) done();
    requestAnimationFrame(tick);
  }
  const again = () => { calm = 0; m?.reset(); if (stopped) { stopped = false; requestAnimationFrame(tick); } };

  const wake = () => { next = 0; last = -1; if (still) again(); else if (resting) { resting = false; requestAnimationFrame(tick); } };   // 쉬는 중이었어도 한 장은 그린다
  let lost = false;   // 휴대폰은 숨은 탭의 그래픽 연결을 끊기도 한다
  canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); lost = true; });
  canvas.addEventListener('webglcontextrestored', () => machine(canvas, quality).then(made => { m = made; lost = false; wake(); }, console.error));
  const ready = machine(canvas, quality).then(made => {
    m = made; born = clock(); last = -1; start = born - length;
    phone.addEventListener('change', () => { to = place(aim); from = structuredClone(to); start = clock() - length; });
    let size = box.clientWidth + 'x' + box.clientHeight + '@' + devicePixelRatio;
    addEventListener('resize', () => { const to = box.clientWidth + 'x' + box.clientHeight + '@' + devicePixelRatio; if (!canvas.isConnected || to === size) return; size = to; m.resize(); wake(); });   // 챗봇은 다 그린 뒤 캔버스를 그림으로 바꾸고 치운다
    new IntersectionObserver(list => { seen = list.at(-1).isIntersecting; }).observe(box); tick();
  }, e => { console.error(e); m = null; done(); });
  if (!still && matchMedia('(hover:hover)').matches) addEventListener('pointermove', e => { pointer.px = e.clientX / innerWidth * 2 - 1; pointer.py = e.clientY / innerHeight * 2 - 1; }, { passive: true });
  return {
    hold(on) { if (on === away < Infinity) return; away = on ? clock() + .45 : Infinity; box.classList.toggle('away', on); if (!on) last = -1; },   // 휴대폰에서 긴 글이 화면을 덮으면 시계를 감추고 쉰다
    stop() { if (still) calm = Math.max(calm, COUNT - 1); },
    fly(name, seconds = 2.4) {
      if (aim === name) return;
      const time = clock(); if (m) pose(time);
      riding = aim === 'hero' && !still && time - start >= length; from = structuredClone(now); aim = name; to = place(name); start = time; length = Math.max(.001, seconds);
      if (m && resting) { resting = false; last = -1; requestAnimationFrame(tick); } else if (still) again();
    },
  };
}
