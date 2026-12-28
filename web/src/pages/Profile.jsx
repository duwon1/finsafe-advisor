import { useEffect, useState } from 'react';
import { Gate, Problem } from '../parts/Gate.jsx';
import { ask, call, keep } from '../parts/server.js';
import { useAttempt } from '../parts/useAttempt.js';

const TYPES = [   // 글은 rules/survey.py의 ABOUT과 같다
  ['안정형', '예금 이자 정도면 충분해요. 원금은 지키고 싶어요.'],
  ['안정추구형', '큰 손해는 싫지만 예금보다는 더 받고 싶어요.'],
  ['위험중립형', '수익이 더 난다면 어느 정도 손해는 괜찮아요.'],
  ['적극투자형', '손해를 보더라도 높은 수익을 바라요.'],
  ['공격투자형', '원금을 많이 잃을 수 있어도 큰 수익을 원해요.'],
];
const day = iso => new Date(iso + 'T00:00').toLocaleDateString('ko-KR', { year: 'numeric', month: 'long', day: 'numeric' });
const go = path => { location.href = path; };
const changing = () => new URLSearchParams(location.search).has('change');   // 상담 화면의 메뉴에서 왔다

/** 투자성향. 확인한 적이 있으면 그대로인지 묻고(ask), 없거나 바뀌었으면 고르게 한다(pick). */
export function Profile() {
  const [me, setMe] = useState(null), [view, setView] = useState(''), [problem, attempt] = useAttempt();
  useEffect(() => {
    attempt(async () => {
      const got = await ask('/api/me');
      setMe(got); setView(got.guide || changing() ? 'pick' : 'ask');
    })();
  }, []);
  const show = next => attempt(() => setView(next));   // 화면을 넘기면 앞의 까닭은 지운다

  const same = attempt(async () => {
    if ((await ask('/api/profile', { unchanged: true })).ok) return go(keep('/chat'));
    setMe(await ask('/api/me')); setView('pick');   // 보고 있는 사이에 1년이 지났다
  });
  const back = () => changing() ? go(keep('/chat')) : show('ask')();
  const start = attempt(async event => {
    event.preventDefault();
    await call('/api/risk', { risk_type: new FormData(event.target).get('risk') });
    go(keep('/chat'));
  });
  const signOut = attempt(async () => { await call('/api/logout', {}); go('/'); });
  const leave = attempt(async () => {
    if (!confirm('탈퇴하시겠어요? 투자성향과 지난 상담이 모두 지워지고, 되돌릴 수 없어요.')) return;
    await call('/api/leave', {}); go('/');
  });
  return (
    <Gate>
      <main hidden={view !== 'ask'}>
        <h1>{me?.risk_type && `투자성향은 ${me.risk_type}이에요`}</h1>
        <p className="lead">그사이 소득이나 재산, 투자 목적이 바뀌었나요?</p>
        <dl className="facts"><div><dt>확인한 날</dt><dd>{me?.diagnosed_on && day(me.diagnosed_on)}</dd></div><div><dt>추천받을 수 있는 상품</dt><dd>{me?.grades && `위험등급 ${me.grades} 상품, 예금, 보험`}</dd></div></dl>
        <p className="small">위험등급은 숫자가 작을수록 위험해요.</p>
        <div className="acts"><button className="solid" onClick={same}>그대로예요</button><button className="line" onClick={show('pick')}>바뀌었어요</button></div>
      </main>
      <main id="pick" hidden={view !== 'pick'}>
        <h1>투자성향을 알려 주세요</h1>
        <p className="lead">{me?.state === '기한 지남' ? me.guide : '은행이나 증권사에서 받은 결과가 있으면 그대로 고르세요.'}</p>
        <a className="line unsure" href={me ? keep('/survey') : '/survey'}>모르면 질문 11개로 알아보기</a>
        <form onSubmit={start}>
          <fieldset className="types"><legend>투자성향</legend>
            {TYPES.map(([name, words]) => <label key={name}><input type="radio" name="risk" value={name} required /><span><b>{name}</b>{words}</span></label>)}
          </fieldset>
          <div className="acts"><button className="solid">시작하기</button><button className="line" type="button" hidden={!me || !!me.guide} onClick={back}>취소</button></div>
        </form>
      </main>
      <Problem>{problem}</Problem>
      <footer className="gate-foot"><button onClick={signOut}>로그아웃</button><button hidden={!me?.member} onClick={leave}>탈퇴하기</button></footer>
    </Gate>
  );
}
