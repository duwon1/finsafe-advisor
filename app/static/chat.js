// 상담 화면. 서버가 준 글은 언제나 글자로만 넣는다(textContent).
const $ = id => document.getElementById(id);
const el = (tag, cls, ...kids) => { const e = document.createElement(tag); if (cls) e.className = cls; e.append(...kids.filter(k => k !== null && k !== undefined)); return e; };
const [app, log, chips, text, send, scroll] = ['app', 'log', 'chips', 'text', 'send', 'scroll'].map($);
const DOING = {   // 한 단계가 끝나면 다음에 하는 일
  '투자성향': '말씀에서 기간과 금액을 읽고 있어요', '읽은 조건': '투자성향에 맞는 상품만 남기고 있어요', '투자성향에 맞는 등급만 남김': '상품을 고르고 이유를 쓰고 있어요',
  'AI가 상품을 고름': '꼭 원하시는 것이 있는지 보고 있어요', '꼭 원하는 것': '제가 쓴 말이 상품 설명과 맞는지 다시 읽고 있어요', 'AI가 자기 말을 다시 검사': '제가 쓴 말이 상품 설명과 맞는지 다시 읽고 있어요', '근거 확인': '거의 다 됐어요' };
let busy = false;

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
function source(words) {
  const q = el('q', 'source', words);
  if (words.length <= LONG) return q;
  const more = el('button', 'more', '모두 보기');
  more.type = 'button'; q.classList.add('cut');
  more.onclick = () => { q.classList.remove('cut'); more.remove(); };
  return el('div', '', q, more);
}
function reasons(card) {
  return el('ul', 'reasons', ...card.reasons.map(r => r.text.includes(r.quote)   // AI의 말이 아니라 상품 설명의 문장이다
    ? el('li', '', el('small', '', '상품 설명에 적힌 말'), source(r.text)) : el('li', '', r.text, source(r.quote))));
}
const warn = card => card.cautions?.length ? el('section', 'warn', el('h4', '', '꼭 알아 두세요'), ...card.cautions.map(words => el('q', '', words))) : null;
function cardBox(card, number) {
  const needs = card.needs.length ? el('ul', 'needs', ...card.needs.map(n => el('li', n.answer === '맞음' ? 'met' : 'unmet', `${n.need}: ${n.answer}`))) : null;
  const pick = el('button', 'line pick', '이 상품으로 할게요');
  pick.dataset.id = card.product_id;
  pick.onclick = () => choose(card.product_id);
  return el('article', 'card', el('h3', '', `${number}. ${card.name}`), el('p', 'grade', card.grade), needs, reasons(card), warn(card), pick);
}
function receipt(card) {
  const more = el('button', 'line', '더 물어보기'), again = el('button', 'solid', '새 상담');
  more.onclick = () => text.focus();
  again.onclick = guard(fresh);
  return el('article', 'card receipt', el('p', 'grade', '고르신 상품'), el('h3', '', card.name), el('p', 'grade', card.grade), reasons(card), warn(card), el('div', 'acts', more, again));
}
function check(c) {
  if (c.shown === '그대로') return el('li', '', el('em', '', '맞음'), el('div', '', c.before));
  return el('li', 'fixed', el('em', '', c.after ? '고침' : '지움'), el('div', '', el('del', '', c.before), c.after ? el('ins', '', el('q', '', c.after)) : null, el('small', '', `까닭: ${c.why ?? ''}`)));
}
function look(steps) {
  const fixed = steps.flatMap(s => s.checks).filter(c => c.shown !== '그대로').length;
  return el('details', 'look', el('summary', '', fixed ? `검사 과정 보기 (AI가 고친 말 ${fixed}개)` : '검사 과정 보기'),
    el('ol', 'steps', ...steps.map(s => el('li', s.checks.length ? 'key' : '', el('h4', '', s.title), s.text ? el('p', '', s.text) : null, s.checks.length ? el('ul', 'checks', ...s.checks.map(check)) : null, s.note ? el('small', 'grade', s.note) : null))));
}
function show(m) {
  const box = el('div', m.role === '고객' ? 'say me' : 'say', el('p', '', m.text), m.quote && !m.text.includes(m.quote) ? source(m.quote) : null,
    m.cards.length ? el('div', 'cards', ...m.cards.map((c, i) => cardBox(c, i + 1))) : null, m.receipt ? receipt(m.receipt) : null, m.steps?.length ? look(m.steps) : null);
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
  for (const b of [send, $('new'), $('add'), ...chips.children, ...log.querySelectorAll('.receipt button')]) b.disabled = on;
  if (on) for (const b of log.querySelectorAll('.pick')) b.disabled = true;
}

// ---- 하는 일 ----
const guard = work => (...args) => work(...args).catch(error => notice(told(error), true));   // 조용히 실패하지 않게 한다
const told = error => error instanceof TypeError || !error.message ? '연결이 끊겼어요. 잠시 뒤에 다시 시도해 주세요.' : error.message;
async function load() {
  const view = await (await call('/api/chat')).json();
  log.replaceChildren(); view.messages.forEach(show); after(view); lock(view.busy);
  if (view.busy) { log.classList.remove('first'); log.append(el('p', 'now', '답을 만들고 있어요')); setTimeout(guard(load), 1500); }   // 답을 만드는 동안 새로 고친 화면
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
  }) : [el('p', '', '아직 없어요')]));
}
async function past(t, button) {
  if (busy) return;
  const talk = await (await call(`/api/talks/${t.chat_id}`)).json();
  log.classList.remove('first');
  log.replaceChildren(el('p', 'notice', `${day(talk.created_at)} 상담이에요. 읽기만 할 수 있어요.`)); talk.messages.forEach(show);
  for (const b of log.querySelectorAll('.pick, .receipt .acts')) b.remove();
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
  const mine = show({ role: '고객', text: words, cards: [] }), now = el('p', 'now', '말씀을 읽고 있어요');
  log.querySelectorAll('.notice.problem').forEach(n => n.remove());
  log.classList.remove('first'); log.append(now); if (typed) { text.value = ''; grow(); } lock(true); down();
  let last = { type: 'error', text: '연결이 끊겼어요. 잠시 뒤에 다시 시도해 주세요.' };
  try {
    const reader = (await call('/api/chat/say', { text: words })).body.pipeThrough(new TextDecoderStream()).getReader();
    for (let rest = '', part; !(part = await reader.read()).done;) {
      const lines = (rest + part.value).split('\n');
      rest = lines.pop();
      for (const line of lines) { const e = JSON.parse(line); if (e.type === 'step') now.textContent = DOING[e.title] ?? now.textContent; else last = e; }
    }
  } catch (error) { last = { type: 'error', text: told(error) }; }
  now.remove(); lock(false);
  if (last.type === 'done') { const boxes = last.messages.map(show); after(last); boxes[0].scrollIntoView({ block: 'nearest' }); if (boxes[0].offsetHeight < scroll.clientHeight) down(); else mine.scrollIntoView(); }
  else { mine.remove(); notice(last.text, true); if (!text.value) { text.value = words; grow(); } relight().catch(() => {}); }
  text.focus();
}
async function relight() { after(await (await call('/api/chat')).json()); }
async function choose(id) {
  if (busy) return;
  lock(true);
  try { const view = await (await call('/api/chat/choose', { product_id: id })).json(); lock(false); view.messages.forEach(show); after(view); down(); }
  catch (error) { lock(false); notice(told(error), true); }
}
function grow() { text.style.height = 'auto'; text.style.height = text.scrollHeight + 'px'; }
function menu(open) { app.classList.toggle('open', open); $('menu').setAttribute('aria-expanded', open); }

$('form').onsubmit = e => { e.preventDefault(); say(text.value); };
text.oninput = grow;
text.onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); say(text.value); } };   // 한글을 조합하는 중의 Enter는 보내기가 아니다
$('new').onclick = guard(fresh);
$('back').firstElementChild.onclick = guard(load);
$('out').onclick = guard(async () => { await call('/api/logout', {}); location.href = '/'; });
$('menu').onclick = e => { e.stopPropagation(); menu(!app.classList.contains('open')); };
document.querySelector('.main').addEventListener('click', () => menu(false));
addEventListener('keydown', e => { if (e.key === 'Escape') menu(false); });

// ---- 발표용: 주소 뒤에 ?demo를 붙였을 때만 새 상품을 넣을 수 있다 ----
if (new URLSearchParams(location.search).has('demo')) {
  $('add').hidden = false;
  $('add').onclick = () => $('product').showModal();
  $('product').onclose = async () => {
    if ($('product').returnValue !== 'ok') return;
    const f = new FormData($('product').querySelector('form')), grade = f.get('grade');
    try {
      const made = await (await call('/api/chat/product', { name: f.get('name'), category: f.get('category'), kind: f.get('kind'), grade: grade ? +grade : null, protected: f.has('protected'), description: f.get('description') })).json();
      menu(false); notice(`새 상품 '${made.name}'을 넣었어요. 이 상담에서만 쓰여요.`);
    } catch (error) { notice(error.message || '상품을 넣지 못했어요. 빈칸이 없는지 봐 주세요.', true); }
  };
}

const me = await (await call('/api/me')).json();
$('name').textContent = me.label;
$('risk').textContent = `투자성향: ${me.risk_type}`;
await load();
text.focus();
if (log.classList.contains('first') && innerWidth > 820) import('/static/stage.js').then(({ stage }) => stage($('stage'), 'chat', true));
