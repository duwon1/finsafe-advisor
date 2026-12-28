import { Gate } from '../parts/Gate.jsx';

/** 구글에서 돌아온 화면. 토큰을 서버에 내는 일은 entries/arrive.js가 하고, 그 코드는 HTML 안에 들어간다. */
export function Arrive() {
  return (
    <Gate home={false}>
      <main>
        <p className="lead" role="status">로그인하는 중이에요</p>
        <p className="small">오래 걸리면 <a href="/login">다시 로그인해 주세요</a></p>
        <noscript><p className="problem">이 브라우저에서는 로그인할 수 없어요. 자바스크립트를 켜 주세요.</p></noscript>
      </main>
    </Gate>
  );
}
