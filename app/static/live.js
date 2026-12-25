// 살아 있는 말: 답을 만드는 동안 서버가 보내는 단계를 받아, AI가 자기 말을 고치는 모습을 대화 안에서 보여 준다.
// 버린 말은 화면에 나오는 첫 순간부터 '버린 말' 표와 점선 취소선이 붙어 있다. 권하는 말로 읽히는 순간이 없어야 한다.
import { el, still } from './el.js';

const OUT = 'cubic-bezier(.2,.8,.2,1)', LINE = 'cubic-bezier(.6,0,.3,1)';
const rest = ms => new Promise(done => setTimeout(done, ms));
const move = (node, frames, ms, more) => still() ? null : node.animate(frames, { duration: ms, easing: OUT, fill: 'backwards', ...more });
const AGAIN = '추천 이유가 상품 설명과 맞는지 다시 확인하고 있어요';
const DOING = {   // 한 단계가 끝나면 다음에 하는 일
  '투자성향': '말씀하신 기간과 금액을 확인하고 있어요', '읽은 조건': '투자성향에 맞는 상품을 추리고 있어요', '투자성향에 맞는 등급만 남김': '상품을 고르고 추천 이유를 쓰고 있어요',
  'AI가 상품을 고름': '꼭 원하시는 조건이 있는지 확인하고 있어요', '꼭 원하는 것': AGAIN, 'AI가 자기 말을 다시 검사': AGAIN, '근거 확인': '꼭 알아 두실 점을 찾고 있어요' };
const PATIENCE = 4500;   // 답이 다 온 뒤에 고치는 모습을 보여 주느라 더 기다리게 하는 시간의 끝

// ---- 검사한 말 한 줄 ----
export function check(c) {
  if (c.shown === '그대로') return el('li', 'kept', el('em', '', '통과'), el('span', '', c.before));
  return el('li', 'fixed',
    el('div', 'truth', el('small', '', c.after ? '상품 설명 원문' : '답변에서 뺐어요'), c.after ? el('ins', '', el('q', '', c.after)) : null),
    el('p', 'wrong', el('b', 'tag', '쓰지 않은 문장'), ' ', el('del', '', c.before)),
    el('small', 'why', `이유: ${c.why ?? ''}`));
}

// 버린 말이 크게 나왔다가, 줄이 그어지고, 그 자리에 상품 설명의 문장이 놓인다. nap(ms)은 다음 장면까지 기다린다.
export async function correct(item, nap, turn = () => {}) {
  const wrong = item.querySelector('.wrong'), why = item.querySelector('.why'), truth = item.querySelector('.truth');
  if (still()) return turn('바꿈');
  item.style.minHeight = item.offsetHeight + 'px';   // 끝난 모습의 높이를 먼저 잡아 두어 아래가 흔들리지 않게 한다
  item.classList.add('big'); turn('버림');
  move(wrong, { opacity: [0, 1] }, 140); why.style.visibility = 'hidden';
  await nap(500);
  why.style.visibility = ''; move(why, { opacity: [0, 1] }, 240);
  await nap(620);
  item.classList.add('struck');
  await nap(520);
  const from = wrong.getBoundingClientRect(), size = parseFloat(getComputedStyle(wrong).fontSize), old = why.getBoundingClientRect();
  item.classList.remove('big'); turn('바꿈');
  const to = wrong.getBoundingClientRect(), next = why.getBoundingClientRect(), k = size / parseFloat(getComputedStyle(wrong).fontSize);
  move(wrong, { transform: [`translateY(${from.top - to.top}px) scale(${k})`, 'none'] }, 440);
  move(why, { transform: [`translateY(${old.top - next.top}px)`, 'none'] }, 440);
  move(truth, { opacity: [0, 1], transform: ['translateY(-26px)', 'none'] }, 560, { delay: 130 });
  await nap(1200);
  item.style.minHeight = '';
}

// 상품을 몇 개 가운데 몇 개 남겼는지 눈으로 보이게 한다. 서버의 글이 이 모양이 아니면 그리지 않는다
function sieve(words) {
  const [, kept, out] = /^허용 (\d+)건, 제외 (\d+)건$/.exec(words) ?? [];
  if (!kept || +kept + +out > 40) return null;
  const row = el('span', 'sieve', ...Array.from({ length: +kept + +out }, (_, i) => el('i', i < +kept ? 'in' : '')));
  row.setAttribute('aria-hidden', 'true');
  return row;
}

// ---- 답을 만드는 동안의 말풍선 ----
export function living(words, app, follow) {
  const said = el('span', '', words), doing = el('p', 'doing', el('i', 'pen'), said), heard = el('dl', 'heard'), work = el('div', 'work');
  const pane = el('div', 'pane', doing, heard, work), box = el('div', 'say live', pane);
  doing.setAttribute('role', 'status'); heard.setAttribute('aria-live', 'off'); work.setAttribute('aria-live', 'off');
  let queue = Promise.resolve(), end = Infinity, fixes = 0;
  const pace = () => 1 / (1 + .3 * Math.max(0, fixes - 1));   // 여러 개를 고치면 뒤로 갈수록 빨라진다
  const nap = ms => still() ? null : rest(Math.max(0, Math.min(ms * pace(), end - performance.now())));
  const tell = words => { said.textContent = words; };
  const light = name => { app.classList.toggle('dark', name === '버림' && box.isConnected); app.classList.toggle('lit', name === '바꿈'); };

  function morph(change) {   // 말풍선이 커지는 것을 이어서 보여 준다
    const was = pane.getBoundingClientRect(); change(); const now = pane.getBoundingClientRect();
    follow();
    if (now.width > was.width + 40 || now.height > was.height) move(pane, { clipPath: [`inset(0 ${Math.max(0, now.width - was.width)}px ${Math.max(0, now.height - was.height)}px 0 round 6px 24px 24px 24px)`, 'inset(0 0 0 0 round 6px 24px 24px 24px)'] }, 420);
  }
  function hear(s) {
    const row = el('div', '', el('dt', '', s.title), el('dd', '', s.text, sieve(s.text)));
    morph(() => { box.classList.add('wide'); heard.append(row); });
    move(row, { opacity: [0, 1] }, 400, { delay: 120 });
  }
  async function review(s) {
    const list = el('ul', 'checks'), part = el('section', '', el('h4', '', s.text), list);
    morph(() => { box.classList.add('wide'); heard.hidden = true; work.append(part); });
    for (const c of s.checks) {
      if (c.after) await Promise.race([document.fonts.load('400 30px "Noto Serif KR"', c.after), rest(400)]);   // 명조가 늦게 와서 글씨가 바뀌어 보이지 않게 한다
      const item = check(c);
      morph(() => list.append(item));
      if (c.shown === '그대로') { move(item, { opacity: [0, 1] }, 260); if (end === Infinity) await nap(280); continue; }   // 답이 다 왔으면 맞는 말을 보여 주느라 기다리게 하지 않는다
      fixes++;
      await correct(item, nap, what => { light(what); tell(what === '버림' ? '이 문장은 쓰지 않을게요' : c.after ? '상품 설명에 있는 문장으로 바꿨어요' : '이 문장은 답변에서 뺐어요'); });
      light();
    }
  }
  return {
    box, pane,
    step(s) { queue = queue.then(() => s.checks.length ? review(s) : hear(s)).then(() => tell(DOING[s.title] ?? said.textContent)); },
    finish() { end = performance.now() + PATIENCE; return queue; },
    clear() { light(); box.remove(); },
  };
}

// ---- 접기: 살아 있던 말풍선이 그대로 답이 되고, 바꾼 문장은 상품의 제자리로 날아간다 ----
const same = (a, b) => { const n = Math.floor(Math.min(a.length, b.length) * .7); return n > 5 && a.includes(b.slice(0, n)); };   // '있다'와 '있습니다'는 같은 문장이다
export function fold(live, box, settle) {
  const was = live.pane.getBoundingClientRect();
  const moved = [...live.box.querySelectorAll('.truth q')].map(q => ({ words: q.textContent, at: q.getBoundingClientRect(), size: getComputedStyle(q).fontSize }));
  live.box.replaceWith(box); settle();
  if (still()) return;
  const pane = box.querySelector('.pane'), now = pane.getBoundingClientRect(), round = 'round 6px 24px 24px 24px';
  for (const m of moved) { m.target = [...box.querySelectorAll('.card q, .lead p')].find(q => same(q.textContent, m.words)); m.to = m.target?.getBoundingClientRect(); }   // 움직이기 전에 자리를 잰다
  move(pane, [{ transform: `translateY(${was.top - now.top}px)`, clipPath: `inset(0 0 ${Math.max(0, now.height - was.height)}px 0 ${round})` }, { transform: 'none', clipPath: `inset(0 0 0 0 ${round})` }], 640);
  move(box.querySelector('.lead'), { opacity: [0, 1] }, 420, { delay: 100 });
  for (const card of box.querySelectorAll('.card')) [...card.children].forEach((part, i) => move(part, { opacity: [0, 1], transform: ['translateY(12px)', 'none'] }, 460, { delay: 80 + i * 110 }));
  const trace = box.querySelector('.look summary');
  if (moved.length && trace) move(trace, [{ backgroundColor: '#eef1f4', color: '#141517' }, { backgroundColor: '#eef1f4', color: '#141517', offset: .5 }, {}], 1300);
  for (const { words, at, size, target, to } of moved) {
    if (!target) continue;
    const k = parseFloat(getComputedStyle(target).fontSize) / parseFloat(size), ghost = el('q', 'ghost', words);
    Object.assign(ghost.style, { left: at.left + 'px', top: at.top + 'px', width: at.width + 'px', fontSize: size });
    ghost.setAttribute('aria-hidden', 'true'); document.body.append(ghost);
    ghost.animate([{ transform: 'none', opacity: 1 }, { opacity: 1, offset: .78 }, { transform: `translate(${to.left - at.left}px,${to.top - at.top}px) scale(${k})`, opacity: 0 }], { duration: 680, easing: LINE, fill: 'forwards' }).onfinish = () => ghost.remove();
    move(target, [{ opacity: 0 }, { opacity: 0, color: '#eef1f4', offset: .35 }, { opacity: 1, color: '#eef1f4', offset: .46 }, {}], 1500);
  }
}
