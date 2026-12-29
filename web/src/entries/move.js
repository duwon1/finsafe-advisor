// 시계가 있는 화면(메인, 로그인, 투자성향, 설문, 개인정보, 이용 안내)이 함께 쓰는 스크립트. 시계는 한 번만 켜고, 화면을 옮길 때는 서버가 준 HTML에서 앞의 글만 갈아 끼운다.
// 누구에게 어느 화면을 줄지는 서버가 정한다. 하나라도 어긋나면(상담 화면, 연결 끊김) 보통의 이동으로 돌아간다.
import { through } from '../parts/go.js';

const box = document.getElementById('stage'), spots = new Map();   // spots: 방문 기록마다 보고 있던 스크롤 자리
const pose = () => box.classList.contains('dim') ? 'gate' : 'hero', nap = ms => new Promise(done => setTimeout(done, ms));
let root = document.getElementById('root'), turn = 0, here = history.state?.at ?? 0, stop;

// 글을 화면에 칠한 다음에 시계를 켠다. 준비하는 동안은 느린 휴대폰에서 아무것도 그려지지 않는다
const clock = new Promise(done => requestAnimationFrame(() => setTimeout(done))).then(() => import('../clock/stage.js')).then(({ stage }) => stage(box, pose()));
/** 화면마다 다른 일(data-start)을 시작한다. start는 그 일을 끝내는 함수를 돌려준다. */
const begin = async () => { const { start } = root.dataset, own = start && await import(/* @vite-ignore */ start); stop = own?.start(root, clock); };
begin();

/** 새 화면이 쓰는 파일 가운데 아직 없는 것을 받는다. 모양은 다 읽힐 때까지 기다린다. */
const bring = next => Promise.all([...next.querySelectorAll('link[rel=stylesheet], link[rel=modulepreload]')].filter(link => !document.head.querySelector(`link[href="${link.getAttribute('href')}"]`)).map(link => {
  const mine = document.importNode(link);
  document.head.append(mine);
  return mine.rel === 'stylesheet' && new Promise((done, fail) => { mine.onload = done; mine.onerror = fail; });
}));

async function move(path, back = false) {
  const mine = ++turn;
  let to = path;
  try {
    const got = await fetch(path);
    to = got.url;
    const next = new DOMParser().parseFromString(await got.text(), 'text/html'), body = next.getElementById('root');
    if (!got.ok || !next.getElementById('stage')) throw new Error('시계가 없는 화면');
    await Promise.all([bring(next), body.dataset.start && import(/* @vite-ignore */ body.dataset.start)]);
    if (mine !== turn) return;   // 기다리는 사이에 다른 곳을 눌렀다
    root.inert = true; root.classList.add('away');
    await nap(160);
    if (mine !== turn) return;
    stop?.();
    if (!back) spots.set(here, scrollY);
    history.scrollRestoration = 'manual';
    if (back) history.replaceState(history.state, '', to); else history.pushState({ at: ++here }, '', to);
    box.className = next.getElementById('stage').className;
    document.title = next.title;
    body.classList.add('away');
    root.replaceWith(body); root = body;
    scrollTo(0, back ? spots.get(here) ?? 0 : 0);
    await begin();
    if (pose() === 'gate') clock.then(c => c.fly('gate'));   // 메인은 보이는 장면에 맞춰 스스로 바꾼다
    requestAnimationFrame(() => root.classList.remove('away'));
    const title = root.querySelector('main:not([hidden]) h1') ?? root;   // 화면을 읽어 주는 기기가 새 화면의 제목부터 읽게 한다
    title.tabIndex = -1; title.focus({ preventScroll: true });
  } catch { if (mine === turn) if (back) location.reload(); else location.href = to; }
}
through(move);

addEventListener('click', e => {
  const a = e.target.closest('a[href]');
  if (!a || e.defaultPrevented || e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || a.target || a.origin !== location.origin || a.pathname.startsWith('/auth/')) return;   // 새 창으로 열기와 구글로 가는 길은 그대로 둔다
  e.preventDefault(); move(a.href);
});
addEventListener('popstate', e => { spots.set(here, scrollY); here = e.state?.at ?? 0; move(location.href, true); });
addEventListener('pagehide', () => { history.scrollRestoration = 'auto'; });   // 문서를 새로 여는 화면에 다녀오면 브라우저가 스크롤 자리를 되찾는다
matchMedia('(prefers-reduced-motion:reduce)').addEventListener('change', () => location.reload());   // 켜 둔 채 '움직임 줄이기'를 바꾸면 새로 연다
