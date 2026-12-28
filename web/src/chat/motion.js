// 상담 화면의 움직임. React가 그린 요소를 받아 움직이기만 하고, 무엇을 그릴지는 정하지 않는다.
const OUT = 'cubic-bezier(.2,.8,.2,1)', LINE = 'cubic-bezier(.6,0,.3,1)', ROUND = 'round 6px 24px 24px 24px';
export const still = () => matchMedia('(prefers-reduced-motion:reduce)').matches;
export const rest = ms => new Promise(done => setTimeout(done, ms));
export const move = (node, frames, ms, more) => node && !still() && node.animate(frames, { duration: ms, easing: OUT, fill: 'backwards', ...more });
const size = node => parseFloat(getComputedStyle(node).fontSize);

/** 말풍선이 커지는 것을 이어서 보여 준다. was: 바뀌기 전의 자리 */
export function widen(pane, was) {
  const now = pane.getBoundingClientRect();
  if (now.width > was.width + 40 || now.height > was.height) move(pane, { clipPath: [`inset(0 ${Math.max(0, now.width - was.width)}px ${Math.max(0, now.height - was.height)}px 0 ${ROUND})`, `inset(0 0 0 0 ${ROUND})`] }, 420);
}

/** 버린 말이 크게 나왔다가, 줄이 그어지고, 그 자리에 상품 설명의 문장이 놓인다. nap(ms)은 다음 장면까지 기다린다. */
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
  const from = wrong.getBoundingClientRect(), large = size(wrong), old = why.getBoundingClientRect();
  item.classList.remove('big'); turn('바꿈');
  const to = wrong.getBoundingClientRect(), next = why.getBoundingClientRect();
  move(wrong, { transform: [`translateY(${from.top - to.top}px) scale(${large / size(wrong)})`, 'none'] }, 440);
  move(why, { transform: [`translateY(${old.top - next.top}px)`, 'none'] }, 440);
  move(truth, { opacity: [0, 1], transform: ['translateY(-26px)', 'none'] }, 560, { delay: 130 });
  await nap(1200);
  item.style.minHeight = '';
}

/** 접기 전에, 살아 있는 말풍선과 바꾼 문장들의 자리를 적어 둔다. */
export const measure = live => ({
  pane: live.querySelector('.pane').getBoundingClientRect(),
  moved: [...live.querySelectorAll('.truth q')].map(q => ({ words: q.textContent, at: q.getBoundingClientRect(), size: size(q) })),
});
const same = (a, b) => { const n = Math.floor(Math.min(a.length, b.length) * .7); return n > 5 && a.includes(b.slice(0, n)); };   // '있다'와 '있습니다'는 같은 문장이다

/** 살아 있던 말풍선이 그대로 답이 되고, 바꾼 문장은 상품의 제자리로 날아간다. */
export function fold({ pane: was, moved }, box) {
  if (still()) return;
  const pane = box.querySelector('.pane'), now = pane.getBoundingClientRect();
  for (const m of moved) { m.target = [...box.querySelectorAll('.card q, .lead p')].find(q => same(q.textContent, m.words)); m.to = m.target?.getBoundingClientRect(); }   // 움직이기 전에 자리를 잰다
  move(pane, [{ transform: `translateY(${was.top - now.top}px)`, clipPath: `inset(0 0 ${Math.max(0, now.height - was.height)}px 0 ${ROUND})` }, { transform: 'none', clipPath: `inset(0 0 0 0 ${ROUND})` }], 640);
  move(box.querySelector('.lead'), { opacity: [0, 1] }, 420, { delay: 100 });
  for (const card of box.querySelectorAll('.card')) [...card.children].forEach((part, i) => move(part, { opacity: [0, 1], transform: ['translateY(12px)', 'none'] }, 460, { delay: 80 + i * 110 }));
  if (moved.length) move(box.querySelector('.look summary'), [{ backgroundColor: '#eef1f4', color: '#141517' }, { backgroundColor: '#eef1f4', color: '#141517', offset: .5 }, {}], 1300);
  for (const { words, at, size: from, target, to } of moved) {
    if (!target) continue;
    const ghost = document.createElement('q');
    ghost.className = 'ghost'; ghost.textContent = words; ghost.setAttribute('aria-hidden', 'true');
    Object.assign(ghost.style, { left: at.left + 'px', top: at.top + 'px', width: at.width + 'px', fontSize: from + 'px' });
    document.body.append(ghost);
    ghost.animate([{ transform: 'none', opacity: 1 }, { opacity: 1, offset: .78 }, { transform: `translate(${to.left - at.left}px,${to.top - at.top}px) scale(${size(target) / from})`, opacity: 0 }], { duration: 680, easing: LINE, fill: 'forwards' }).onfinish = () => ghost.remove();
    move(target, [{ opacity: 0 }, { opacity: 0, color: '#eef1f4', offset: .35 }, { opacity: 1, color: '#eef1f4', offset: .46 }, {}], 1500);
  }
}

/** 고른 상품이 영수증처럼 말풍선 아래로 나온다. */
export const print = box => move(box.querySelector('.receipt'), { clipPath: ['inset(0 0 100% 0)', 'inset(0 0 0 0)'], transform: ['translateY(-26px)', 'none'] }, 900, { easing: 'cubic-bezier(.3,.7,.2,1)', fill: 'none' });
