// 상담 화면. 서버가 준 글은 언제나 글자로만 넣는다(textContent). 답을 만드는 동안의 모습은 live.js에 있다.
import { el, still } from './el.js';
import { check, correct, fold, living } from './live.js';
const $ = id => document.getElementById(id);
const [app, log, chips, text, send, scroll] = ['app', 'log', 'chips', 'text', 'send', 'scroll'].map($);
let busy = false, waiting = null, watching = 0, seen = { suggestions: [], choosable: [] }, glass = { stop() {} };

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
const tuck = (words, ...inside) => el('details', 'proof', el('summary', '', words), ...inside);
const lines = card => el('ul', 'reasons', ...card.lines.map(l => el('li', '', el('p', '', l.text), tuck('근거 보기', source(l.source.text, l.source.label)))));
const fits = card => card.fits.length ? el('section', 'fits', el('h4', '', '맞는 점'), el('ul', '', ...card.fits.map(words => el('li', '', words)))) : null;
// 답의 근거가 된 원문. 많으면 접어 둔다
function grounds(list) {
  const all = list.map(s => source(s.text, s.label));
  return all.length > 2 ? [tuck(`근거 원문 ${all.length}개 보기`, ...all)] : all;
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
  pick.onclick = () => choose(card.product_id, number);
  return el('article', 'card', el('h3', '', el('span', '', `${number}번`), ' ', el('span', '', card.name)), grade(card.grade), el('div', 'because', needs, lines(card), fits(card)), warn(card), el('div', 'take', pick));
}
function cards(list) {
  const box = el('div', 'cards' + (list.length === 1 ? ' one' : ''), ...list.map((c, i) => cardBox(c, i + 1)));
  box.style.setProperty('--n', list.length);
  return box;
}
// 상담 요약: 대화에서 나온 것을 모은 종이 한 장
function receipt(s) {
  const more = el('button', 'line', '더 물어보기'), again = el('button', 'solid', '새 상담');
  more.onclick = () => text.focus();
  again.onclick = guard(fresh);
  const known = s.understood ? el('section', s.understood === '확인함' ? '' : 'unsure', el('h4', '', '이해 확인'), el('p', '', s.note)) : null;
  const ask = s.to_ask.length ? el('section', '', el('h4', '', '판매사에 물어보실 것'), el('ul', '', ...s.to_ask.map(words => el('li', '', words)))) : null;
  return el('article', 'card receipt', el('header', '', el('p', '', '상담 요약'), el('h3', '', s.name), grade(s.grade)), known || ask ? el('div', 'notes', known, ask) : null, warn(s), el('div', 'acts', more, again));
}
// 이해 확인의 보기. 답하면 잠기고, 고른 것이 표시된다
function options(list, question) {
  const box = el('div', 'options', ...list.map(words => { const b = el('button', '', words); b.type = 'button'; b.onclick = () => say(words); return b; }));
  box.setAttribute('role', 'group'); box.setAttribute('aria-label', question);
  return box;
}
const latest = (selector, root = log) => [...root.querySelectorAll(selector)].at(-1);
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
  if (mine) {
    for (const b of latest('.options')?.children ?? []) { b.disabled = true; if (latest('.say')?.contains(b)) b.classList.toggle('chosen', b.textContent === m.text); }
    const box = el('div', 'say me', el('p', '', m.text)); log.append(box); return box;
  }
  const [trace, process] = m.steps?.length && !m.options.length ? look(m.steps) : [null, null];   // 묻는 말에는 보기만 둔다
  const box = el('div', m.cards.length ? 'say wide' : 'say', el('div', 'pane',
    el('div', 'lead', el('p', '', m.text), m.cards.length ? trace : null), ...grounds(m.sources), m.options.length ? options(m.options, m.text) : null, m.cards.length ? null : trace, process,
    m.cards.length ? cards(m.cards) : null), m.summary ? receipt(m.summary) : null);
  if (m.summary) for (const b of latest('.cards')?.querySelectorAll('.pick') ?? []) b.closest('.card').classList.toggle('chosen', b.dataset.id === m.summary.product_id);
  log.append(box);
  return box;
}
function after(view) {
  seen = view;
  log.classList.toggle('first', !log.querySelector('.me'));   // 고객이 말하기 전에는 인사말을 크게 보여 준다
  // 고를 수 있는 것은 마지막에 권한 상품뿐이다
  const last = latest('.cards'), asked = latest('.say')?.querySelector('.options');
  for (const b of log.querySelectorAll('.pick')) b.disabled = !(last?.contains(b) && view.choosable.includes(b.dataset.id));
  for (const b of log.querySelectorAll('.options button')) b.disabled = b.parentElement !== asked;   // 마지막 말이 묻고 있을 때만 고를 수 있다
  for (const b of asked?.children ?? []) b.classList.remove('chosen');
  chips.replaceChildren(...view.suggestions.map(words => { const b = el('button', '', words); b.type = 'button'; b.onclick = () => say(words); return b; }));
}
function lock(on) {
  busy = on;
  app.classList.toggle('busy', on);
  for (const b of [send, $('new'), $('add'), ...chips.children, ...log.querySelectorAll('.receipt button')]) b.disabled = on;
  if (on) for (const b of log.querySelectorAll('.pick, .options button')) b.disabled = true;
}

// ---- 하는 일 ----
const guard = work => (...args) => work(...args).catch(error => notice(told(error), true));   // 조용히 실패하지 않게 한다
const told = error => error instanceof TypeError || !error.message ? '연결이 끊겼어요. 잠시 뒤에 다시 시도해 주세요.' : error.message;
async function load() {
  const view = await (await call('/api/chat')).json();
  log.replaceChildren(); view.messages.forEach(show); after(view); lock(view.busy);
  const said = view.messages.filter(m => m.role === '고객').length;
  if (view.busy) {   // 답을 만드는 동안 새로 고친 화면
    if (view.pending) { show({ role: '고객', text: view.pending }); waiting = { words: view.pending, said }; }
    log.classList.remove('first'); log.append(living('답변을 준비하고 있어요', app, down).box); watch();
  } else if (waiting) {
    if (said <= waiting.said) giveBack(waiting.words, '답을 만들지 못했어요. 다시 보내 주세요.');
    waiting = null;
  }
  down();
  $('foot').hidden = false; $('back').hidden = true;
  if (!view.busy) guard(talks)();
}
// 답이 끝났는지 다시 본다. 잠깐 끊겨도 그만두지 않고, 간격만 12초까지 늘린다
function watch(failed = 0) {
  clearTimeout(watching);
  watching = setTimeout(async () => {
    try { await load(); } catch (error) { if (failed === 1) notice(told(error), true); watch(failed + 1); }
  }, Math.min(1500 * 2 ** failed, 12000));
}
// 답하지 못한 말은 입력 칸에 되돌려 준다
function giveBack(words, problem) { notice(problem, true); if (words && !text.value) { text.value = words; grow(); } }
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
  for (const b of log.querySelectorAll('.options button')) b.disabled = true;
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
  } else { live.clear(); mine.remove(); if (!await recover(words)) giveBack(words, last.text); }
  text.focus();
}
// 실패한 뒤에는 서버의 대화를 통째로 다시 그린다. 서버는 이미 들었는데 답만 끊겼을 수도 있다. 서버에 닿지 않으면 마지막으로 본 모습대로 버튼을 다시 연다
async function recover(words) {
  const count = log.querySelectorAll('.me').length;
  try { await load(); } catch { lock(false); after(seen); }
  const mine = log.querySelectorAll('.me');
  return mine.length > count && [...mine].at(-1).textContent === words;   // 다른 탭에서 한 말을 이 말로 세지 않는다
}
// 고른 상품이 영수증처럼 말풍선 아래로 나온다
function print(box) { if (!still()) box.querySelector('.receipt').animate({ clipPath: ['inset(0 0 100% 0)', 'inset(0 0 0 0)'], transform: ['translateY(-26px)', 'none'] }, { duration: 900, easing: 'cubic-bezier(.3,.7,.2,1)' }); }
async function choose(id, number) {   // 이해 확인 질문을 AI가 만들어서 몇 초 걸린다
  if (busy) return;
  const words = `${number}번으로 할게요`, mine = show({ role: '고객', text: words }), live = living('고르신 상품을 확인하고 있어요', app, down);
  log.querySelectorAll('.notice.problem').forEach(n => n.remove());
  mine.classList.add('new'); live.box.classList.add('new'); log.append(live.box); lock(true); down();
  try {
    const view = await (await call('/api/chat/choose', { product_id: id })).json();
    live.clear(); lock(false);
    const boxes = view.messages.slice(1).map(show);   // 첫 말은 이미 그린 고객의 말이다
    after(view); down(); boxes.filter(b => b.querySelector('.receipt')).forEach(print);
  } catch (error) { live.clear(); mine.remove(); if (!await recover(words)) giveBack('', told(error)); }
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

const ask = dialog => { dialog.returnValue = ''; dialog.showModal(); };   // 지난번 답을 지운다. Esc로 닫으면 그대로 남는 브라우저가 있다
$('leave').onclick = () => ask($('leaving'));
$('leaving').onclose = guard(async () => { if ($('leaving').returnValue !== 'ok') return; menu(false); await call('/api/leave', {}); location.href = '/'; });

// ---- 발표용: 주소 뒤에 ?demo를 붙였을 때만 새 상품을 넣을 수 있다 ----
if (new URLSearchParams(location.search).has('demo')) {
  $('add').hidden = false;
  $('add').onclick = () => ask($('product'));
  $('product').onclose = async () => {
    if ($('product').returnValue !== 'ok') return;
    const f = new FormData($('product').querySelector('form')), grade = f.get('grade');
    try {
      const made = await (await call('/api/chat/product', { name: f.get('name'), category: f.get('category'), kind: f.get('kind'), grade: grade ? +grade : null, protected: f.has('protected'), description: f.get('description') })).json();
      menu(false); notice(`'${made.name}' 상품을 넣었어요. 새 상담을 시작하면 사라져요.`);
    } catch (error) { notice(error.message || '상품을 넣지 못했어요. 빈칸이 없는지 봐 주세요.', true); }
  };
}

try {
  const me = await (await call('/api/me')).json();
  $('name').textContent = me.label;
  $('risk').textContent = `투자성향: ${me.risk_type}`;
  $('leave').hidden = !me.member;   // 여럿이 함께 쓰는 계정은 지울 수 없다
  await load();
  text.focus();
} catch (error) { notice(told(error), true); }   // 회원 정보를 불러오지 못해도 까닭은 보여 준다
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
