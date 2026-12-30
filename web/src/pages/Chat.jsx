import { Fragment, useEffect, useLayoutEffect, useReducer, useRef, useState } from 'react';
import { flushSync } from 'react-dom';
import { Deleting, Leaving, NewProduct, openDialog } from '../chat/Dialogs.jsx';
import { Living } from '../chat/Living.jsx';
import { waker } from '../chat/awake.js';
import { fold, measure, print } from '../chat/motion.js';
import { hang } from '../chat/photo.js';
import { Say } from '../chat/Say.jsx';
import { day, Side } from '../chat/Side.jsx';
import { isFirst, marks, mine, start, talk } from '../chat/talk.js';
import { cx } from '../parts/cx.js';
import { Brand } from '../parts/Brand.jsx';
import { ask, call, demo, lines, LOST, told } from '../parts/server.js';

const WAKING = 'AI를 켜는 중 (보통 1분 안, 길면 3분쯤 걸립니다)';
const ai = waker(() => ask('/api/chat/wake', {}, { stay: true }));

const Notice = ({ words, problem }) => <p className={cx('notice', problem && 'problem')} role={problem ? 'alert' : undefined}>{words}</p>;

/** 상담 화면. 상태와 규칙은 chat/talk.js에, 말풍선의 모양은 chat/Say.jsx에, 답을 만드는 동안의 모습은 chat/Living.jsx에 있다. */
export function Chat() {
  const [s, act] = useReducer(talk, start);
  const [menu, setMenu] = useState(false), [light, setLight] = useState(''), [practice, setPractice] = useState(false), [doomed, setDoomed] = useState(null);   // doomed: 지울지 묻고 있는 지난 상담
  const stage = useRef(null), log = useRef(null), scroll = useRef(null), text = useRef(null), side = useRef(null), menuButton = useRef(null), living = useRef(null), leaving = useRef(null), deleting = useRef(null), product = useRef(null);
  const clock = useRef({ stop() {} }), waiting = useRef(null), watching = useRef(0);   // waiting: 답을 만드는 동안 새로 연 화면이 기다리는 말
  const opening = useRef(null), latest = useRef(s);   // opening: 대화를 처음 받는 일
  useLayoutEffect(() => { latest.current = s; });   // 기다린 뒤에 이어 하는 일은 그때의 상태를 봐야 한다

  const down = () => { scroll.current.scrollTop = scroll.current.scrollHeight; };
  const now = a => flushSync(() => act(a));   // 바로 그린다. 다음 줄에서 자리를 재거나 내린다
  const notice = (words, problem) => { now({ type: 'notice', words, problem }); down(); };
  const guard = work => async (...args) => { try { await work(...args); } catch (error) { setMenu(false); notice(told(error), true); } };   // 조용히 실패하지 않게 한다. 메뉴가 열려 있으면 알림을 가린다
  const grow = () => { const t = text.current; t.style.height = 'auto'; t.style.height = t.scrollHeight + 'px'; };
  const ready = () => matchMedia('(pointer:coarse)').matches ? text.current.blur() : text.current.focus();   // 휴대폰에서는 자판이 올라와 답을 가린다
  const bubble = n => log.current.querySelector(`[data-n="${n}"]`);

  // ---- 서버의 대화를 그대로 보여 주기 ----
  async function load(again) {   // again: 답을 기다리며 다시 볼 때. 위로 올려 읽는 고객을 끌어내리지 않는다
    const got = await ask('/api/chat'), said = got.messages.filter(mine).length;
    now({ type: 'loaded', ...got });
    if (got.busy) {   // 답을 만드는 동안 새로 고친 화면
      if (got.pending) waiting.current = { words: got.pending, said };
      watch();
    } else if (waiting.current) {
      if (said <= waiting.current.said) giveBack(waiting.current.words, '답변하지 못했습니다. 다시 보내 주세요.');
      waiting.current = null;
    }
    if (!again || !got.busy) down();
    return got;
  }
  // 답이 끝났는지 다시 본다. 잠깐 끊겨도 그만두지 않고, 간격만 12초까지 늘린다
  function watch(failed = 0) {
    clearTimeout(watching.current);
    watching.current = setTimeout(async () => {
      try { await load(true); } catch (error) { if (failed === 1) notice(told(error), true); watch(failed + 1); }
    }, Math.min(1500 * 2 ** failed, 12000));
  }
  // 답하지 못한 말은 입력 칸에 되돌려 준다
  function giveBack(words, problem) {
    notice(problem, true);
    if (words && !text.current.value) { text.current.value = words; grow(); }
  }
  // 실패한 뒤에는 서버의 대화를 다시 본다. 서버는 이미 들었는데 답만 끊겼을 수도 있다. 서버에 닿지 않으면 마지막으로 본 모습대로 단추를 다시 연다
  async function heard(words, before) {
    try {
      const { messages, pending } = await load(), all = [...messages.filter(mine).map(m => m.text), ...(pending ? [pending] : [])];
      return all.length > before && all.at(-1) === words;   // 다른 탭에서 한 말을 이 말로 세지 않는다
    } catch { now({ type: 'free' }); return false; }
  }

  // AI가 잠들어 있었으면 켜지는 동안 그렇다고 알린다. 금방 대답하면 알리지 않는다
  function waitFor(doing) {
    const waking = ai.rouse();
    if (!waking) return;
    const late = setTimeout(() => living.current?.wait(WAKING), 1500);
    waking.then(() => { clearTimeout(late); living.current?.wait(doing); });
  }

  // ---- 하는 일 ----
  async function say(words) {
    words = words.trim();
    if (!words) return;
    await opening.current;   // 대화를 받기도 전에 보낸 말은 받은 뒤에 보낸다
    const { busy, messages, chat_id } = latest.current;
    if (busy) return;
    const at = messages.length, before = messages.filter(mine).length;
    clock.current.stop();
    if (!text.current.value || text.current.value.trim() === words) { text.current.value = ''; grow(); }
    now({ type: 'asked', words, doing: '조건 확인 중' }); down(); waitFor('조건 확인 중');
    let last = { type: 'error', text: LOST };
    try {
      for await (const line of lines(await call('/api/chat/say', { text: words, chat_id }))) if (line.type === 'step') living.current.step(line); else last = line;
    } catch (error) { last = { type: 'error', text: told(error) }; }
    if (last.type === 'done') {
      ai.stay();
      await living.current.finish();
      const was = measure(living.current.box);
      now({ ...last, type: 'answered' });
      const answer = bubble(at + 1);
      if (answer.offsetHeight < scroll.current.clientHeight) down(); else bubble(at).scrollIntoView();
      fold(was, answer); print(answer);
    } else {
      now({ type: 'unsaid' });
      if (!await heard(words, before)) giveBack(words, last.text);
    }
    ready();
  }
  async function choose(id, number) {   // 이해 확인 질문을 AI가 만들어서 몇 초 걸린다
    if (s.busy) return;
    const words = `${number}번 상품 선택`, at = s.messages.length, before = s.messages.filter(mine).length;
    now({ type: 'asked', words, doing: '선택한 상품 확인 중' }); down(); waitFor('선택한 상품 확인 중');
    try {
      const got = await ask('/api/chat/choose', { product_id: id, chat_id: s.chat_id });
      ai.stay();
      now({ ...got, type: 'answered', messages: got.messages.slice(1) });   // 첫 말은 이미 그린 고객의 말이다
      const answer = bubble(at + 1);
      if (answer.offsetHeight < scroll.current.clientHeight) down(); else bubble(at).scrollIntoView();
      if (got.messages[1].summary) print(answer);
    } catch (error) {
      now({ type: 'unsaid' });
      if (!await heard(words, before)) giveBack('', told(error));
    }
    ready();
  }
  const fresh = guard(async () => { await call('/api/chat/new', {}); setMenu(false); await load(); ready(); });
  // 지난 상담을 지금 상담으로 바꾼다. 예전 투자성향으로 한 상담은 이어 갈 수 없어 보여 주기만 한다
  const open = guard(async t => {
    if (s.busy) return;
    const { ok, text: why } = await ask(`/api/talks/${t.chat_id}/open`, {});
    if (ok) { setMenu(false); await load(); ready(); return; }
    const old = await ask(`/api/talks/${t.chat_id}`);
    now({ type: 'past', talk: { ...old, chat_id: t.chat_id, why } });
    setMenu(false); scroll.current.scrollTop = 0;
  });
  const drop = guard(async () => {
    await call(`/api/talks/${doomed.chat_id}/delete`, {});
    now({ type: 'deleted', chat_id: doomed.chat_id });
    if (s.past?.chat_id === doomed.chat_id) await fresh(); else side.current.focus();   // 누른 단추가 사라졌다
  });
  const signOut = guard(async () => { await call('/api/logout', {}); location.href = '/'; });
  const leave = guard(async () => { setMenu(false); await call('/api/leave', {}); location.href = '/'; });
  async function addProduct(form) {
    const grade = form.get('grade');
    try {
      const made = await ask('/api/chat/product', { name: form.get('name'), category: form.get('category'), kind: form.get('kind'), grade: grade ? +grade : null, protected: form.has('protected'), description: form.get('description') });
      setMenu(false); notice(`'${made.name}' 상품을 추가했습니다. 새 상담을 시작하면 사라집니다.`);
    } catch (error) { notice(error.message ? told(error) : '상품을 추가하지 못했습니다. 빈칸이 있는지 확인하세요.', true); }
  }

  useEffect(() => {
    setPractice(demo());
    ai.rouse();   // 고객이 첫 말을 쓰는 동안 켜진다
    opening.current = guard(async () => { await load(); ready(); })();
    opening.current.then(() => hang(stage.current)).then(c => { clock.current = c; });   // 대화를 먼저 보여 주고 시계를 그린다
    return () => clearTimeout(watching.current);
  }, []);
  useEffect(() => {
    if (!menu) return;
    side.current.focus();
    const close = e => { if (e.key === 'Escape') { flushSync(() => setMenu(false)); menuButton.current.focus(); } };
    addEventListener('keydown', close);
    return () => removeEventListener('keydown', close);
  }, [menu]);

  const seen = marks(s), messages = s.past?.messages ?? s.messages;
  const notices = after => s.notices.filter(n => n.after === after).map(n => <Notice key={n.id} {...n} />);
  const enter = e => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229) { e.preventDefault(); say(text.current.value); } };   // 한글을 조합하는 중의 Enter는 보내기가 아니다
  return (
    <>
      <div className={cx('app', s.busy && 'busy', menu && 'open', light)} onClick={e => { if (!side.current.contains(e.target)) setMenu(false); }}>
        <div className="stage" aria-hidden="true" ref={stage} />
        <header className="bar" inert={menu}>
          <button id="menu" aria-expanded={menu} aria-controls="side" ref={menuButton} onClick={e => { e.stopPropagation(); setMenu(!menu); }}><svg width="20" height="14" aria-hidden="true"><path d="M0 1.5h20M0 12.5h13" stroke="currentColor" strokeWidth="2" /></svg>메뉴</button>
          <Brand />
          <span id="risk">{s.me && `투자성향: ${s.me.risk_type}`}</span>
          {practice && <button className="line" disabled={s.busy} onClick={() => openDialog(product)}>새 상품 넣기</button>}
          <button className="line" disabled={s.busy} onClick={fresh}>새 상담</button>
        </header>
        <main className="scroll" inert={menu} ref={scroll}>
          <div className={cx('log', isFirst(s) && 'first')} role="log" aria-live="polite" ref={log}>
            {s.past && <Notice words={`${day(s.past.created_at)} 상담 내역`} />}
            {notices(0)}
            {messages.map((m, n) => (
              <Fragment key={`${s.past?.chat_id ?? s.chat_id}${n}`}>
                <Say message={m} mark={seen[n]} n={n} busy={s.busy} past={!!s.past} onSay={say} onChoose={choose} onMore={() => text.current.focus()} onFresh={fresh} />
                {notices(n + 1)}
              </Fragment>
            ))}
            {s.live && <Living key={messages.length} {...s.live} ref={living} light={setLight} follow={down} />}
          </div>
        </main>
        <footer className="foot" inert={menu} hidden={!!s.past}>
          <div className="chips">{s.suggestions.map(words => <button key={`${messages.length}${words}`} type="button" disabled={s.busy} onClick={() => say(words)}>{words}</button>)}</div>
          <form className="write" onSubmit={e => { e.preventDefault(); say(text.current.value); }}><textarea ref={text} rows="1" maxLength="1000" aria-label="보낼 말" placeholder="예: 노후 자금 3천만 원, 3년" onInput={() => { grow(); ai.rouse(); }} onKeyDown={enter} /><button className="solid" disabled={s.busy}>보내기</button></form>
          <p className="careful">AI 답변은 틀릴 수 있습니다.</p>
        </footer>
        <footer className="foot" inert={menu} hidden={!s.past}><Notice words={s.past?.why} /><button className="solid" onClick={fresh}>새 상담</button></footer>
        <Side ref={side} me={s.me} talks={s.talks} reading={s.past?.chat_id} busy={s.busy} onOpen={open} onDelete={t => { flushSync(() => setDoomed(t)); openDialog(deleting); }} onSignOut={signOut} onLeave={() => openDialog(leaving)} />
      </div>
      <Leaving ref={leaving} onOk={leave} />
      <Deleting ref={deleting} talk={doomed} onOk={drop} />
      <NewProduct ref={product} onOk={addProduct} />
    </>
  );
}
