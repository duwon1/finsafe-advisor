// 상담 화면. 서버가 준 글은 언제나 글자로만 넣는다(textContent). 답을 만드는 동안의 모습은 live.js에 있다.
import { el, still } from './el.js';
import { check, correct, fold, living } from './live.js';
const $ = id => document.getElementById(id);
const [app, log, chips, text, send, scroll] = ['app', 'log', 'chips', 'text', 'send', 'scroll'].map($);
let busy = false, glass = { stop() {} };

async function call(url, body) {
  const r = await fetch(url, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  if (r.status === 401) location.href = '/login';
  if (r.status === 403) location.href = '/profile';
  if (!r.ok) { const { detail } = await r.json().catch(() => ({})); throw new Error(typeof detail === 'string' ? detail : ''); }
  return r;
}
const day = iso => new Date(iso).toLocaleString('ko-KR', { month: 'long', day: 'numeric', hour: 'numeric', minute: '2-digit' });
const down = () => { scroll.scrollTop = scroll.scrollHeight; };
const notice = (words, problem) => { const n = el('p', 'notice' + (problem ? ' problem' : ''), words); if (problem) n.setAttribute('role', 'alert'); log.append(n); down(); return n; };

// ---- 그리기 ----
const LONG = 130;   // 이보다 긴 원문은 몇 줄만 보여 준다
function source(words, label = '근거') {
  const q = el('q', '', words), line = el('p', 'source', label ? el('b', '', label) : null, q);
  if (words.length <= LONG) return line;
  const more = el('button', 'more', '모두 보기');
  more.type = 'button'; line.classList.add('cut');
  more.onclick = () => { line.classList.remove('cut'); more.remove(); };
  return el('div', '', line, more);
}
function reasons(card) {
  return el('ul', 'reasons', ...card.reasons.map(r => r.original   // AI의 말이 아니라 상품 설명의 문장이다
    ? el('li', 'original', el('small', '', '상품 설명 원문'), source(r.text, '')) : el('li', '', el('p', '', r.text), source(r.quote))));
}
const warn = card => card.cautions?.length ? el('section', 'warn', el('h4', '', '꼭 알아 두세요'), ...card.cautions.map(words => el('q', '', words))) : null;
const RISK = ['매우 높은 위험', '높은 위험', '다소 높은 위험', '보통 위험', '낮은 위험', '매우 낮은 위험'];   // 1등급부터 6등급까지의 공식 이름
function grade(words) {   // 위험등급이 있으면 여섯 칸 가운데 어디인지도 그린다. 1등급이 가장 위험하다
  const [, n] = /^위험 ([1-6])등급$/.exec(words) ?? [], row = el('div', 'grade', el('b', '', n ? `${RISK[n - 1]} (${n}등급)` : words));
  if (!n) return row;
  const scale = el('span', 'scale', '높음', ...[1, 2, 3, 4, 5, 6].map(i => el('i', i === +n ? 'on' : '')), '낮음');
  scale.setAttribute('aria-hidden', 'true'); row.append(scale);
  return row;
}
function cardBox(card, number) {
  const needs = card.needs.length ? el('ul', 'needs', ...card.needs.map(n => el('li', n.answer === '맞음' ? 'met' : 'unmet', `${n.need}: ${n.answer === '정보에 없음' ? '확인 못 함' : n.answer}`))) : null;
  const pick = el('button', 'line pick', '이 상품으로 할게요');
  pick.dataset.id = card.product_id;
  pick.onclick = () => choose(card.product_id);
  return el('article', 'card', el('h3', '', el('span', '', `${number}.`), ' ', el('span', '', card.name)), grade(card.grade), el('div', 'because', needs, reasons(card)), warn(card), el('div', 'take', pick));
}
function cards(list) {
  const box = el('div', 'cards' + (list.length === 1 ? ' one' : ''), ...list.map((c, i) => cardBox(c, i + 1)));
  box.style.setProperty('--n', list.length);
  return box;
}
function receipt(card) {
  const more = el('button', 'line', '더 물어보기'), again = el('button', 'solid', '새 상담');
  more.onclick = () => text.focus();
  again.onclick = guard(fresh);
  return el('article', 'card receipt', el('header', '', el('p', '', '선택하신 상품'), el('h3', '', card.name), grade(card.grade)), reasons(card), warn(card), el('div', 'acts', more, again));
}
// AI가 고친 말의 흔적과, 누르면 열리는 검사 과정
function look(steps) {
  const fixed = steps.flatMap(s => s.checks).filter(c => c.shown !== '그대로').length;
  const mark = el('i', 'mark'), summary = el('summary', '', fixed ? mark : null, fixed ? `AI가 고친 문장 ${fixed}개` : '확인 과정 보기'), trace = el('details', 'look' + (fixed ? ' some' : ''), summary);
  mark.setAttribute('aria-hidden', 'true');
  const checked = steps.filter(s => s.checks.length), plain = steps.filter(s => !s.checks.length);
  const process = el('div', 'process',
    ...checked.map(s => el('section', '', el('h4', '', s.text || s.title), el('ul', 'checks', ...s.checks.map(check)), s.note ? el('small', '', s.note) : null)),
    plain.length ? el('dl', 'heard', ...plain.map(s => el('div', '', el('dt', '', s.title), el('dd', '', s.text, s.note ? el('small', '', s.note) : null)))) : null);
  process.hidden = true;
  trace.ontoggle = async () => {   // 펼칠 때마다 고친 모습을 한 번 다시 보여 준다
    process.hidden = !trace.open;
    if (trace.open) process.scrollIntoView({ block: 'nearest', behavior: still() ? 'auto' : 'smooth' });
    if (trace.open) for (const item of process.querySelectorAll('.fixed')) await correct(item, ms => new Promise(done => setTimeout(done, ms * .5)));
  };
  return [trace, process];
}
function show(m) {
  const mine = m.role === '고객';
  if (mine) { const box = el('div', 'say me', el('p', '', m.text)); log.append(box); return box; }
  const [trace, process] = m.steps?.length ? look(m.steps) : [null, null];
  const box = el('div', m.cards.length ? 'say wide' : 'say', el('div', 'pane',
    el('div', 'lead', el('p', '', m.text), m.cards.length ? trace : null), m.quote && !m.text.includes(m.quote) ? source(m.quote) : null, m.cards.length ? null : trace, process,
    m.cards.length ? cards(m.cards) : null), m.receipt ? receipt(m.receipt) : null);
  if (m.receipt) for (const b of [...log.querySelectorAll('.cards')].at(-1)?.querySelectorAll('.pick') ?? []) b.closest('.card').classList.toggle('chosen', b.dataset.id === m.receipt.product_id);
  log.append(box);
  return box;
}
function after(view) {
  log.classList.toggle('first', !log.querySelector('.me'));   // 고객이 말하기 전에는 인사말을 크게 보여 준다
  // 고를 수 있는 것은 마지막에 권한 상품뿐이다
  const last = [...log.querySelectorAll('.cards')].at(-1);
  for (const b of log.querySelectorAll('.pick')) b.disabled = !(last?.contains(b) && view.choosable.includes(b.dataset.id));
  chips.replaceChildren(...view.suggestions.map(words => { const b = el('button', '', words); b.type = 'button'; b.onclick = () => say(words); return b; }));
}
function lock(on) {
  busy = on;
  app.classList.toggle('busy', on);
  for (const b of [send, $('new'), $('add'), ...chips.children, ...log.querySelectorAll('.receipt button')]) b.disabled = on;
  if (on) for (const b of log.querySelectorAll('.pick')) b.disabled = true;
}

// ---- 하는 일 ----
const guard = work => (...args) => work(...args).catch(error => notice(told(error), true));   // 조용히 실패하지 않게 한다
const told = error => error instanceof TypeError || !error.message ? '연결이 끊겼어요. 잠시 뒤에 다시 시도해 주세요.' : error.message;
async function load() {
  const view = await (await call('/api/chat')).json();
  log.replaceChildren(); view.messages.forEach(show); after(view); lock(view.busy);
  if (view.busy) { log.classList.remove('first'); log.append(living('답변을 준비하고 있어요', app, down).box); setTimeout(guard(load), 1500); }   // 답을 만드는 동안 새로 고친 화면
  down();
  $('foot').hidden = false; $('back').hidden = true;
  if (!view.busy) talks();
}
async function talks() {
  const list = await (await call('/api/talks')).json();
  $('talks').replaceChildren(...(list.length ? list.map(t => {
    const b = el('button', '', el('span', '', t.title), el('small', '', day(t.created_at)));
    b.onclick = () => guard(past)(t, b);
    return b;
  }) : [el('p', '', '지난 상담이 없어요')]));
}
async function past(t, button) {
  if (busy) return;
  const talk = await (await call(`/api/talks/${t.chat_id}`)).json();
  log.classList.remove('first');
  log.replaceChildren(el('p', 'notice', `${day(talk.created_at)} 상담 기록이에요. 보기만 할 수 있어요.`)); talk.messages.forEach(show);
  for (const b of log.querySelectorAll('.take, .receipt .acts')) b.remove();
  for (const b of $('talks').children) b.removeAttribute('aria-current');
  button.setAttribute('aria-current', 'true');
  $('foot').hidden = true; $('back').hidden = false; scroll.scrollTop = 0; menu(false);
}
async function fresh() {
  await call('/api/chat/new', {});
  menu(false); await load(); text.focus();
}
async function say(words) {
  words = words.trim();
  if (busy || !words) return;
  const typed = text.value === '' || text.value.trim() === words;
  glass.stop();
  const mine = show({ role: '고객', text: words, cards: [] }), live = living('말씀하신 내용을 읽고 있어요', app, down);
  log.querySelectorAll('.notice.problem').forEach(n => n.remove());
  log.classList.remove('first'); mine.classList.add('new'); live.box.classList.add('new'); log.append(live.box); if (typed) { text.value = ''; grow(); } lock(true); down();
  let last = { type: 'error', text: '연결이 끊겼어요. 잠시 뒤에 다시 시도해 주세요.' };
  try {
    const reader = (await call('/api/chat/say', { text: words })).body.pipeThrough(new TextDecoderStream()).getReader();
    for (let rest = '', part; !(part = await reader.read()).done;) {
      const lines = (rest + part.value).split('\n');
      rest = lines.pop();
      for (const line of lines) { const e = JSON.parse(line); if (e.type === 'step') live.step(e); else last = e; }
    }
  } catch (error) { last = { type: 'error', text: told(error) }; }
  if (last.type === 'done') {
    await live.finish(); lock(false);
    const [box, ...others] = last.messages.map(show);
    after(last);
    fold(live, box, () => { box.after(...others); if (box.offsetHeight < scroll.clientHeight) down(); else mine.scrollIntoView(); });
    if (box.querySelector('.receipt')) print(box);
  } else { live.clear(); lock(false); mine.remove(); notice(last.text, true); if (!text.value) { text.value = words; grow(); } relight().catch(() => {}); }
  text.focus();
}
async function relight() { after(await (await call('/api/chat')).json()); }
// 고른 상품이 영수증처럼 말풍선 아래로 나온다
function print(box) { if (!still()) box.querySelector('.receipt').animate({ clipPath: ['inset(0 0 100% 0)', 'inset(0 0 0 0)'], transform: ['translateY(-26px)', 'none'] }, { duration: 900, easing: 'cubic-bezier(.3,.7,.2,1)' }); }
async function choose(id) {
  if (busy) return;
  lock(true);
  try { const view = await (await call('/api/chat/choose', { product_id: id })).json(); lock(false); const boxes = view.messages.map(show); after(view); down(); boxes.filter(b => b.querySelector('.receipt')).forEach(print); }
  catch (error) { lock(false); notice(told(error), true); }
}
function grow() { text.style.height = 'auto'; text.style.height = text.scrollHeight + 'px'; }
function menu(open) { for (const e of document.querySelectorAll('.bar, .scroll, .foot')) e.inert = open; app.classList.toggle('open', open); $('menu').setAttribute('aria-expanded', open); if (open) $('side').focus(); }

$('form').onsubmit = e => { e.preventDefault(); say(text.value); };
text.oninput = grow;
text.onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); say(text.value); } };   // 한글을 조합하는 중의 Enter는 보내기가 아니다
$('new').onclick = guard(fresh);
$('back').firstElementChild.onclick = guard(load);
$('out').onclick = guard(async () => { await call('/api/logout', {}); location.href = '/'; });
$('menu').onclick = e => { e.stopPropagation(); menu(!app.classList.contains('open')); };
app.addEventListener('click', e => { if (!$('side').contains(e.target)) menu(false); });
addEventListener('keydown', e => { if (e.key === 'Escape' && app.classList.contains('open')) { menu(false); $('menu').focus(); } });

// ---- 발표용: 주소 뒤에 ?demo를 붙였을 때만 새 상품을 넣을 수 있다 ----
if (new URLSearchParams(location.search).has('demo')) {
  $('add').hidden = false;
  $('add').onclick = () => $('product').showModal();
  $('product').onclose = async () => {
    if ($('product').returnValue !== 'ok') return;
    const f = new FormData($('product').querySelector('form')), grade = f.get('grade');
    try {
      const made = await (await call('/api/chat/product', { name: f.get('name'), category: f.get('category'), kind: f.get('kind'), grade: grade ? +grade : null, protected: f.has('protected'), description: f.get('description') })).json();
      menu(false); notice(`'${made.name}' 상품을 넣었어요. 새 상담을 시작하면 사라져요.`);
    } catch (error) { notice(error.message || '상품을 넣지 못했어요. 빈칸이 없는지 봐 주세요.', true); }
  };
}

const me = await (await call('/api/me')).json();
$('name').textContent = me.label;
$('risk').textContent = `투자성향: ${me.risk_type}`;
await load();
text.focus();
// 시계는 두 번 그리고 멈춘다: 밝은 모습과, 빛을 낮춘 모습. 멈추면 그림 두 장으로 바꾸고 그래픽 카드를 놓아준다. 답을 만드는 모델이 같은 그래픽 카드를 쓴다.
// AI가 자기 말을 버리는 동안(.dark) 막힌 그림이, 설명서의 말이 놓이면(.lit) 빛이 드는 그림이 보인다
$('stage').addEventListener('rest', () => {
  const scene = $('stage').querySelector('canvas:not(.photo)'), first = !$('stage').querySelector('.photo'), photo = document.createElement('canvas'), c = photo.getContext('2d', { willReadFrequently: true });
  const w = photo.width = scene.width, h = photo.height = scene.height; photo.className = first ? 'photo open' : 'photo shut';
  c.drawImage(scene, 0, 0);
  const pixels = c.getImageData(0, 0, w, h), p = pixels.data;
  for (let i = 0; i < p.length; i += 4) { const a = Math.max(p[i], p[i + 1], p[i + 2]); if (a) { const m = 255 / a; p[i] *= m; p[i + 1] *= m; p[i + 2] *= m; } p[i + 3] = a; }   // 까만 곳은 비워서 방의 색이 비치게 한다
  c.putImageData(pixels, 0, 0);
  if (first) { scene.style.visibility = 'hidden'; $('stage').append(photo); glass.fly('shut'); setTimeout(glass.stop, 1800); return; }
  scene.getContext('webgl2').getExtension('WEBGL_lose_context')?.loseContext(); scene.remove(); $('stage').append(photo);
});
import('/static/stage.js').then(({ stage }) => { glass = stage($('stage'), 'chat', true, Math.min(1, Math.sqrt(1.3e6 / (innerWidth * innerHeight)))); setTimeout(glass.stop, 3000); });
