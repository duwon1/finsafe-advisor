import { useEffect, useRef, useState } from 'react';
import { Gate, Problem } from '../parts/Gate.jsx';
import { go } from '../parts/go.js';
import { ask, call, keep, told } from '../parts/server.js';

/** 아이디 로그인. 구글 설정 없이 켰을 때의 화면이다. */
export function Login() {
  const [accounts, setAccounts] = useState([]), [picked, setPicked] = useState(null), [problem, setProblem] = useState('');
  const form = useRef(null), submit = useRef(null);
  useEffect(() => { ask('/api/demo').then(setAccounts, () => {}); }, []);   // 목록을 받지 못해도 직접 적어 들어갈 수 있다

  function pick(account) {
    const { login_id, password } = form.current.elements;
    login_id.value = account.login_id; password.value = account.password;
    setPicked(account); setProblem(''); submit.current.focus();
  }
  async function enter(event) {
    event.preventDefault();
    const { login_id, password } = form.current.elements;
    try {
      await call('/api/login', { login_id: login_id.value.trim(), password: password.value }, { stay: true });
      go(keep('/profile'));
    } catch (error) { setProblem(told(error, '로그인하지 못했습니다. 잠시 후 다시 시도해 주세요.')); }
  }
  return (
    <Gate>
      <main>
        <h1>로그인</h1>
        <p className="lead">아이디와 비밀번호를 입력하세요.</p>
        <form ref={form} onSubmit={enter}>
          <label className="field">아이디<input id="login_id" autoComplete="username" autoCapitalize="none" spellCheck="false" required /></label>
          <label className="field">비밀번호<input id="password" type="password" autoComplete="current-password" required /></label>
          <Problem>{problem}</Problem>
          <button className="solid" ref={submit}>로그인</button>
        </form>
        <section className="demo">
          <h2>간편 로그인</h2><p>계정을 누르면 자동으로 입력됩니다.</p>
          <ul>{accounts.map(a => (
            <li key={a.login_id}><button type="button" aria-pressed={picked ? a === picked : undefined} onClick={() => pick(a)}><b>{a.label}</b><small>{`${a.about}, ${a.risk_type ?? '진단 전'}`}</small></button></li>
          ))}</ul>
        </section>
      </main>
    </Gate>
  );
}
