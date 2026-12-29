import { useEffect, useReducer } from 'react';
import { Gate, Problem } from '../parts/Gate.jsx';
import { back, go } from '../parts/go.js';
import { ask, call, keep } from '../parts/server.js';
import { useAttempt } from '../parts/useAttempt.js';
import { start, survey } from './survey.js';

/** 투자성향 알아보기. 문항, 검토, 결과 세 화면을 오간다. 답은 서버에 저장하지 않는다. */
export function Survey() {
  const [s, send] = useReducer(survey, start), [problem, attempt] = useAttempt();
  const act = action => attempt(() => send(action))();   // 화면을 넘기면 앞의 까닭은 지운다
  const q = s.questions[s.at], total = s.questions.length;
  useEffect(() => { attempt(async () => act({ type: 'open', questions: await ask('/api/survey') }))(); }, []);
  useEffect(() => {   // 화면이 바뀌면 맨 위로 올리고, 화면을 읽어 주는 기기가 새 제목부터 읽게 한다
    if (!s.view) return;
    scrollTo(0, 0); document.querySelector('main:not([hidden]) h1').focus({ preventScroll: true });
  }, [s.view, s.at]);

  const before = () => s.fixing || s.at ? act({ type: 'before' }) : back(keep('/profile'));
  const see = attempt(async () => act({ type: 'result', result: await ask('/api/survey', { answers: s.given }) }));
  const begin = attempt(async () => { await call('/api/risk', { risk_type: s.result.risk_type }); go(keep('/chat')); });
  return (
    <Gate>
      <main className="survey" hidden={s.view !== 'question'}>
        <p className="count"><span>{q && `${s.at + 1} / ${total}`}</span><i style={q && { '--done': (s.at + 1) / total }} /></p>
        <h1 tabIndex={-1}>{q?.text}</h1>
        <p className="lead" hidden={!q?.help}>{q?.help}</p>
        <div className="types">{q?.options.map((words, i) => <button key={`${s.at}-${i}`} type="button" className="choice" aria-pressed={s.chosen.includes(i)} onClick={() => act({ type: 'pick', i })}>{words}</button>)}</div>
        <div className="acts"><button className="line" onClick={before}>{s.fixing ? '취소' : '이전'}</button><button className="solid" hidden={!q?.many} disabled={!s.chosen.length} onClick={() => act({ type: 'next' })}>다음</button></div>
      </main>
      <main className="survey" hidden={s.view !== 'review'}>
        <h1 tabIndex={-1}>답변 확인</h1>
        <p className="lead">항목을 누르면 수정할 수 있습니다.</p>
        <ol className="answers">{s.view === 'review' && s.questions.map((q, n) => (
          <li key={n}><button type="button" onClick={() => act({ type: 'fix', n })}><span>{q.text}</span><b>{s.given[n].map(i => q.options[i]).join(', ')}</b></button></li>
        ))}</ol>
        <div className="acts"><button className="solid" onClick={see}>결과 보기</button></div>
      </main>
      <main className="survey" hidden={s.view !== 'result'}>
        <h1 tabIndex={-1}>{s.result && `투자성향은 ${s.result.risk_type}입니다`}</h1>
        <p className="lead">{s.result?.about}</p>
        <p className="lead" hidden={!s.result?.why}>{s.result?.why}</p>
        <dl className="facts"><div><dt>추천받을 수 있는 상품</dt><dd>{s.result && `위험등급 ${s.result.grades} 상품, 예금, 보험`}</dd></div></dl>
        <p className="small">위험등급은 숫자가 작을수록 위험이 높습니다.</p>
        <p className="small">참고용 결과입니다. 금융회사에서 가입할 때는 투자성향 진단을 다시 받아야 합니다. 답변은 저장하지 않고 결과만 저장합니다.</p>
        <div className="acts"><button className="solid" onClick={begin}>시작하기</button><button className="line" onClick={() => act({ type: 'again' })}>다시 하기</button></div>
      </main>
      <Problem>{problem}</Problem>
    </Gate>
  );
}
