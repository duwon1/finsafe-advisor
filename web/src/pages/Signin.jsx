import { Gate } from '../parts/Gate.jsx';

/** 구글 로그인. 숨겨 둔 두 줄은 entries/signin.js가 필요할 때 보인다. */
export function Signin() {
  return (
    <Gate>
      <main>
        <h1>로그인</h1>
        <p className="lead">구글 계정으로 바로 시작할 수 있습니다.</p>
        <p className="problem" id="problem" role="alert" hidden>로그인하지 못했습니다. 다시 시도해 주세요.</p>
        <p className="problem" id="inapp" hidden>앱 안에서 연 화면에서는 구글 로그인을 할 수 없습니다. 메뉴에서 '다른 브라우저로 열기'나 '외부 브라우저로 열기'를 눌러 주세요.</p>
        {/* 색과 여백은 구글이 정한 규칙이다(https://developers.google.com/identity/branding-guidelines). 로고는 구글 주소의 것을 그대로 쓴다 */}
        <a className="google" href="/auth/google"><img src="https://developers.google.com/static/identity/images/g-logo.png" width="22" height="22" alt="" referrerPolicy="no-referrer" />Google로 계속하기</a>
        <p className="small">로그인하면 구글에서 이름, 이메일, 프로필 사진을 받습니다. <a href="/privacy">개인정보 처리방침</a></p>
      </main>
    </Gate>
  );
}
