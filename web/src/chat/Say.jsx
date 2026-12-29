import { useRef, useState } from 'react';
import { flushSync } from 'react-dom';
import { cx } from '../parts/cx.js';
import { Check, Heard } from './Living.jsx';
import { correct, rest, still } from './motion.js';
import { mine } from './talk.js';

const LONG = 130;   // 이보다 긴 원문은 몇 줄만 보여 준다
const RISK = ['매우 높은 위험', '높은 위험', '다소 높은 위험', '보통 위험', '낮은 위험', '매우 낮은 위험'];   // 1등급부터 6등급까지의 공식 이름

function Source({ text, label, url }) {
  const [cut, setCut] = useState(text.length > LONG);
  const line = <p className={cx('source', cut && 'cut')}>{label && <b>{url ? <a href={url} target="_blank" rel="noreferrer">{label}</a> : label}</b>}<q>{text}</q></p>;
  return text.length <= LONG ? line : <div>{line}{cut && <button type="button" className="more" onClick={() => setCut(false)}>더 보기</button>}</div>;
}
const Tuck = ({ title, children }) => <details className="proof"><summary>{title}</summary>{children}</details>;

/** 답의 근거가 된 원문. 많으면 접어 둔다. */
function Grounds({ sources }) {
  const all = sources.map((s, i) => <Source key={i} {...s} />);
  return all.length > 2 ? <Tuck title={`근거 ${all.length}개 보기`}>{all}</Tuck> : all;
}

/** 위험등급이 있으면 여섯 칸 가운데 어디인지도 그린다. 1등급이 가장 위험하다. */
function Grade({ words }) {
  const n = +(/^위험 ([1-6])등급$/.exec(words)?.[1] ?? 0);
  return (
    <div className="grade">
      <b>{n ? `${RISK[n - 1]} (${n}등급)` : words}</b>
      {!!n && <span className="scale" aria-hidden="true">높음{RISK.map((_, i) => <i key={i} className={cx(i + 1 === n && 'on')} />)}낮음</span>}
    </div>
  );
}
const Warn = ({ cautions }) => !!cautions?.length && <section className="warn"><h4>꼭 확인하세요</h4>{cautions.map((words, i) => <q key={i}>{words}</q>)}</section>;

function Card({ card, number, chosen, canPick, past, onChoose }) {
  return (
    <article className={cx('card', chosen && 'chosen')}>
      <h3><span>{number}번</span> <span>{card.name}</span></h3>
      <Grade words={card.grade} />
      <div className="because">
        {!!card.needs.length && <ul className="needs">{card.needs.map((n, i) => <li key={i} className={n.answer === '맞음' ? 'met' : 'unmet'}>{`${n.need}: ${n.answer === '정보에 없음' ? '확인 못 함' : n.answer}`}</li>)}</ul>}
        <ul className="reasons">{card.lines.map((l, i) => <li key={i}><p>{l.text}</p><Tuck title="상품 설명 보기"><Source {...l.source} /></Tuck></li>)}</ul>
        {!!card.fits.length && <section className="fits"><h4>조건에 맞는 점</h4><ul>{card.fits.map((words, i) => <li key={i}>{words}</li>)}</ul></section>}
      </div>
      <Warn cautions={card.cautions} />
      {!past && <div className="take"><button className="line pick" disabled={!canPick} onClick={() => onChoose(card.product_id, number)}>이 상품 선택</button></div>}
    </article>
  );
}

/** 상담 요약: 대화에서 나온 것을 모은 종이 한 장. */
function Receipt({ summary: s, busy, past, onMore, onFresh }) {
  return (
    <article className="card receipt">
      <header><p>상담 요약</p><h3>{s.name}</h3><Grade words={s.grade} /></header>
      {(s.understood || !!s.to_ask.length) && (
        <div className="notes">
          {s.understood && <section className={cx(s.understood !== '확인함' && 'unsure')}><h4>손실 위험</h4><p>{s.note}</p></section>}
          {!!s.to_ask.length && <section><h4>금융회사에 확인할 내용</h4><ul>{s.to_ask.map((words, i) => <li key={i}>{words}</li>)}</ul></section>}
        </div>
      )}
      <Warn cautions={s.cautions} />
      {!past && <div className="acts"><button className="line" disabled={busy} onClick={onMore}>추가 질문</button><button className="solid" disabled={busy} onClick={onFresh}>새 상담</button></div>}
    </article>
  );
}

/** 답변 과정. 여는 단추와 펼친 내용이 놓이는 자리가 달라 둘로 나눠 준다. */
function useLook(steps) {
  const [open, setOpen] = useState(false), inside = useRef(null);
  if (!steps.length) return [];
  const checked = steps.filter(s => s.checks.length), plain = steps.filter(s => !s.checks.length);
  const fixed = checked.flatMap(s => s.checks).filter(c => c.shown !== '그대로').length;
  async function toggle(event) {   // 펼칠 때마다 고친 모습을 한 번 다시 보여 준다
    const now = event.currentTarget.open;
    flushSync(() => setOpen(now));
    if (!now) return;
    inside.current.scrollIntoView({ block: 'nearest', behavior: still() ? 'auto' : 'smooth' });
    for (const item of inside.current.querySelectorAll('.fixed')) await correct(item, ms => rest(ms * .5));
  }
  return [
    <details className={cx('look', fixed && 'some')} onToggle={toggle}><summary>{!!fixed && <i className="mark" aria-hidden="true" />}{fixed ? `AI가 고친 문장 ${fixed}개` : '답변 과정 보기'}</summary></details>,
    <div className="process" ref={inside} hidden={!open}>
      {checked.map((s, i) => <section key={i}><h4>{s.text || s.title}</h4><ul className="checks">{s.checks.map((c, n) => <Check key={n} check={c} />)}</ul>{s.note && <small>{s.note}</small>}</section>)}
      {!!plain.length && <dl className="heard">{plain.map((s, i) => <Heard key={i} step={s} note={s.note} />)}</dl>}
    </div>,
  ];
}

/** 말 하나. mark: 무엇을 누를 수 있는지(talk.js의 marks). */
export function Say({ message: m, mark, n, busy, past, onSay, onChoose, onMore, onFresh }) {
  const [trace, process] = useLook(m.options.length ? [] : m.steps ?? []);   // 묻는 말에는 보기만 둔다
  if (mine(m)) return <div className={cx('say', 'me', m.fresh && 'new')} data-n={n}><p>{m.text}</p></div>;
  const wide = m.cards.length > 0;
  return (
    <div className={cx('say', wide && 'wide')} data-n={n}>
      <div className="pane">
        <div className="lead"><p>{m.text}</p>{wide && trace}</div>
        <Grounds sources={m.sources} />
        {!!m.options.length && (
          <div className="options" role="group" aria-label={m.text}>
            {m.options.map((words, i) => <button key={i} type="button" className={cx(mark.answered === words && 'chosen')} disabled={!mark.canAnswer} onClick={() => onSay(words)}>{words}</button>)}
          </div>
        )}
        {!wide && trace}
        {process}
        {wide && <div className={cx('cards', m.cards.length === 1 && 'one')} style={{ '--n': m.cards.length }}>
          {m.cards.map((card, i) => <Card key={card.product_id} card={card} number={i + 1} past={past} chosen={mark.chosen === card.product_id} canPick={mark.canPick.includes(card.product_id)} onChoose={onChoose} />)}
        </div>}
      </div>
      {m.summary && <Receipt summary={m.summary} busy={busy} past={past} onMore={onMore} onFresh={onFresh} />}
    </div>
  );
}
