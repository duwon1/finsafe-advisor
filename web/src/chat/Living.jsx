// 살아 있는 말: 답을 만드는 동안 서버가 보내는 단계를 받아, AI가 하는 일과 자기 말을 고치는 모습을 대화 안에서 보여 준다.
// 버린 말은 화면에 나오는 첫 순간부터 '버린 말' 표와 점선 취소선이 붙어 있다. 권하는 말로 읽히는 순간이 없어야 한다.
import { useEffect, useImperativeHandle, useRef, useState } from 'react';
import { flushSync } from 'react-dom';
import { cx } from '../parts/cx.js';
import { correct, move, rest, still, widen } from './motion.js';

const DOING = {   // 한 단계가 끝나면 다음에 하는 일. 이름은 app/steps.py의 TITLES와 같다
  '투자성향': '조건 확인 중', '원하는 조건': '투자성향에 맞는 상품 검색 중', '위험등급 확인': '상품 선정 중', '상품 검색': '상품 선정 중',
  'AI 추천': '필수 조건 확인 중', '꼭 필요한 조건': '유의 사항 확인 중', '주의할 점': '상품 비교 중',
};
const PATIENCE = 4500;   // 답이 다 온 뒤에 고치는 모습을 보여 주느라 더 기다리게 하는 시간의 끝

/** 검사한 말 한 줄. */
export function Check({ check: c }) {
  if (c.shown === '그대로') return <li className="kept"><em>통과</em><span>{c.before}</span></li>;
  return (
    <li className="fixed">
      <div className="truth"><small>{c.after ? '상품 설명 원문' : '답변에서 제외'}</small>{c.after && <ins><q>{c.after}</q></ins>}</div>
      <p className="wrong"><b className="tag">쓰지 않은 문장</b> <del>{c.before}</del></p>
      <small className="why">{`이유: ${c.why ?? ''}`}</small>
    </li>
  );
}

/** 상품을 몇 개 가운데 몇 개 남겼는지 눈으로 보이게 한다. 서버의 글이 이 모양이 아니면 그리지 않는다. */
function Sieve({ words }) {
  const [, kept, out] = /^허용 (\d+)건, 제외 (\d+)건$/.exec(words) ?? [], all = +kept + +out;
  return kept && all <= 40 && <span className="sieve" aria-hidden="true">{Array.from({ length: all }, (_, i) => <i key={i} className={cx(i < +kept && 'in')} />)}</span>;
}
export const Heard = ({ step, note, sieve }) => <div><dt>{step.title}</dt><dd>{step.text}{sieve && <Sieve words={step.text} />}{note && <small>{note}</small>}</dd></div>;

/** 답을 만드는 동안의 말풍선. ref로 단계를 하나씩 주고(step), 다 보여 줄 때까지 기다린다(finish). light: 방의 빛을 바꾼다. follow: 새 줄이 보이게 내린다. */
export function Living({ ref, words, fresh, light, follow }) {
  const [said, tell] = useState(words), [heard, setHeard] = useState([]), [reviews, setReviews] = useState([]);
  const box = useRef(null), pane = useRef(null), rows = useRef(null), work = useRef(null);
  const show = useRef({ queue: Promise.resolve(), end: Infinity, fixes: 0 }).current;
  useEffect(() => () => light(''), []);

  useImperativeHandle(ref, () => {
    const nap = ms => still() ? null : rest(Math.max(0, Math.min(ms / (1 + .3 * Math.max(0, show.fixes - 1)), show.end - performance.now())));   // 여러 개를 고치면 뒤로 갈수록 빨라진다
    function grow(change) {
      const was = pane.current.getBoundingClientRect();
      flushSync(change); follow(); widen(pane.current, was);
    }
    function hear(step) {
      grow(() => setHeard(list => [...list, step]));
      move(rows.current.lastElementChild, { opacity: [0, 1] }, 400, { delay: 120 });
    }
    async function review(step) {
      grow(() => setReviews(list => [...list, { text: step.text, checks: [] }]));
      for (const c of step.checks) {
        if (c.after) await Promise.race([document.fonts.load('400 30px "Noto Serif KR"', c.after), rest(400)]);   // 명조가 늦게 와서 글씨가 바뀌어 보이지 않게 한다
        if (!pane.current) return;
        grow(() => setReviews(list => [...list.slice(0, -1), { ...list.at(-1), checks: [...list.at(-1).checks, c] }]));
        const item = work.current.lastElementChild.querySelector('.checks').lastElementChild;
        if (c.shown === '그대로') { move(item, { opacity: [0, 1] }, 260); if (show.end === Infinity) await nap(280); continue; }   // 답이 다 왔으면 맞는 말을 보여 주느라 기다리게 하지 않는다
        show.fixes++;
        await correct(item, nap, what => pane.current && flushSync(() => {
          light(what === '버림' ? 'dark' : 'lit');
          tell(what === '버림' ? '이 문장은 사용하지 않습니다' : c.after ? '상품 설명 원문으로 바꿨습니다' : '이 문장은 답변에서 제외했습니다');
        }));
        if (pane.current) flushSync(() => light(''));
      }
    }
    return {
      get box() { return box.current; },
      wait(words) { if (rows.current && !rows.current.children.length) tell(words); },   // 첫 단계가 오기 전에 기다리는 까닭을 바꿔 적는다
      step(s) {
        show.queue = show.queue.then(() => pane.current && (s.checks.length ? review(s) : hear(s))).then(() => { if (DOING[s.title]) tell(DOING[s.title]); });
      },
      finish() { show.end = performance.now() + PATIENCE; return show.queue; },
    };
  }, []);

  return (
    <div className={cx('say', 'live', (heard.length || reviews.length) && 'wide', fresh && 'new')} ref={box}>
      <div className="pane" ref={pane}>
        <p className="doing" role="status"><i className="pen" /><span>{said}</span></p>
        <dl className="heard" aria-live="off" hidden={reviews.length > 0} ref={rows}>{heard.map((s, i) => <Heard key={i} step={s} sieve />)}</dl>
        <div className="work" aria-live="off" ref={work}>{reviews.map((r, i) => <section key={i}><h4>{r.text}</h4><ul className="checks">{r.checks.map((c, n) => <Check key={n} check={c} />)}</ul></section>)}</div>
      </div>
    </div>
  );
}
