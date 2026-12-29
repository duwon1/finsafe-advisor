import { useEffect, useState } from 'react';
import { Brand } from '../parts/Brand.jsx';
import { Foot } from '../parts/Foot.jsx';
import { Problem } from '../parts/Gate.jsx';
import { RISK } from '../parts/risk.js';
import { ask } from '../parts/server.js';
import { useAttempt } from '../parts/useAttempt.js';
import { cut, find } from './funds.js';

const PAUSE = 600;   // 밀리초

const Marked = ({ text, words }) => cut(text, words).map(([part, hit], i) => hit ? <mark key={i}>{part}</mark> : part);

/** 수록 펀드 찾기. AI가 추천할 때 쓰는 펀드를 운용사별로 보여 준다. 로그인하지 않아도 열린다. */
export function Funds() {
  const [list, setList] = useState(null), [typed, setTyped] = useState(''), [words, setWords] = useState(''), [problem, attempt] = useAttempt(), all = list?.funds ?? [];
  useEffect(() => { attempt(async () => setList(await ask('/api/funds')))(); }, []);
  // "삼성"을 치는 동안 "삼ㅅ", "삼서"를 거친다. 그때마다 목록이 사라지지 않게, 찾은 것이 없으면 잠깐 앞의 목록을 그대로 둔다
  const type = next => { setTyped(next); if (find(all, next).length) setWords(next); };
  useEffect(() => { const wait = setTimeout(() => setWords(typed), PAUSE); return () => clearTimeout(wait); }, [typed]);

  const groups = find(all, words), count = groups.reduce((sum, g) => sum + g.funds.length, 0), searching = !!words.trim();
  const said = problem ? '' : !list ? '목록을 불러오고 있습니다.' : count ? `운용사 ${groups.length}곳, 펀드 ${count.toLocaleString()}개` : searching ? '찾는 펀드가 없습니다. 다른 이름으로 찾아보세요.' : '지금은 볼 수 있는 목록이 없습니다.';
  return (
    <>
      <header className="fund-top"><Brand /></header>
      <main className="funds">
        <h1>수록 펀드 찾기</h1>
        <p className="lead">AI가 추천하고 설명하는 펀드입니다. 운용사는 펀드를 만들고 굴리는 회사입니다.</p>
        <label className="field">운용사 또는 펀드 이름<input type="search" value={typed} onChange={e => type(e.target.value)} placeholder="이름의 일부만 입력해도 됩니다" autoComplete="off" enterKeyHint="search" /></label>
        <p className="sum" role="status">{said}</p>
        <Problem>{problem}</Problem>
        <div className="firms">{groups.map(({ company, funds }) => (
          <details key={company + searching} open={searching}>
            <summary><h2><Marked text={company} words={words} /></h2><span>{funds.length}개</span></summary>
            <ul>{funds.map((fund, i) => <li key={i}><b><Marked text={fund.name} words={words} /></b><span>{fund.kind}</span><span>{fund.grade ? `${RISK[fund.grade - 1]} (${fund.grade}등급)` : '위험등급 정보 없음'}</span></li>)}</ul>
          </details>
        ))}</div>
      </main>
      <Foot note={list?.note ?? ''} />
    </>
  );
}
