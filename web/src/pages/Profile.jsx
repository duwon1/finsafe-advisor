import { useEffect, useState } from 'react';
import { Gate, Problem } from '../parts/Gate.jsx';
import { go } from '../parts/go.js';
import { ask, call, keep } from '../parts/server.js';
import { useAttempt } from '../parts/useAttempt.js';

const TYPES = [   // 글은 rules/survey.py의 ABOUT과 같다
  ['안정형', '예금 이자 수준의 수익에 만족하며 원금 손실을 원하지 않음'],
  ['안정추구형', '큰 손실은 피하면서 예금보다 높은 수익을 기대'],
  ['위험중립형', '더 높은 수익을 위해 어느 정도의 손실은 감수'],
  ['적극투자형', '손실 위험이 있어도 높은 수익을 추구'],
  ['공격투자형', '원금을 크게 잃을 수 있어도 매우 높은 수익을 추구'],
];
const day = iso => new Date(iso + 'T00:00').toLocaleDateString('ko-KR', { year: 'numeric', month: 'long', day: 'numeric' });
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
  useEffect(() => { if (view) document.querySelector('main:not([hidden]) h1').focus({ preventScroll: true }); }, [view]);   // 화면을 읽어 주는 기기가 새 제목부터 읽게 한다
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
    if (!confirm('탈퇴하시겠습니까? 투자성향과 지난 상담이 모두 삭제되며 되돌릴 수 없습니다.')) return;
    await call('/api/leave', {}); go('/');
  });
  return (
    <Gate>
      <main hidden={view !== 'ask'}>
        <h1 tabIndex={-1}>{me?.risk_type && `투자성향은 ${me.risk_type}입니다`}</h1>
        <p className="lead">소득이나 재산, 투자 목적에 변동이 있었나요?</p>
        <dl className="facts"><div><dt>확인한 날</dt><dd>{me?.diagnosed_on && day(me.diagnosed_on)}</dd></div><div><dt>추천받을 수 있는 상품</dt><dd>{me?.grades && `위험등급 ${me.grades} 상품, 예금, 보험`}</dd></div></dl>
        <p className="small">위험등급은 숫자가 작을수록 위험이 높습니다.</p>
        <div className="acts"><button className="solid" onClick={same}>변동 없음</button><button className="line" onClick={show('pick')}>다시 선택</button></div>
      </main>
      <main id="pick" hidden={view !== 'pick'}>
        <h1 tabIndex={-1}>투자성향 선택</h1>
        <p className="lead">{me?.state === '기한 지남' ? me.guide : '은행이나 증권사에서 받은 진단 결과를 선택하세요.'}</p>
        <a className="line unsure" href={me ? keep('/survey') : '/survey'}>모르면 11개 문항으로 확인하기</a>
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
