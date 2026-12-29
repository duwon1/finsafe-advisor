// 화면 목록. build.mjs가 이 표를 보고 HTML을 만든다.
import { Arrive } from './Arrive.jsx';
import { Chat } from './Chat.jsx';
import { Funds } from './Funds.jsx';
import { Login } from './Login.jsx';
import { Main } from './Main.jsx';
import { Notice } from './Notice.jsx';
import { Privacy } from './Privacy.jsx';
import { Profile } from './Profile.jsx';
import { Signin } from './Signin.jsx';
import { Survey } from './Survey.jsx';

/** live: 브라우저에서 React가 이어받는 화면. 나머지는 글이 고정이라 HTML만 나가고, 필요한 만큼의 스크립트만 붙는다.
 *  first: 화면이 맨 먼저 묻는 것. 스크립트를 받는 동안 미리 받아 둔다.
 *  script: 받아서 돌리는 것, inline: HTML 안에 넣는 것(둘 다 entries의 이름). clock: 배경 시계의 밝기. 시계가 있는 화면은 entries/move.js가 열고, script의 start를 부른다. */
export const pages = {
  index: { Page: Main, title: '금융상품 추천 AI', about: '내 투자성향에 맞는 예금, 펀드, 보험을 추천하는 AI, 핀세이프', script: 'main.js', clock: 'hero', styles: ['base', 'main', 'foot'] },
  signin: { Page: Signin, title: '로그인', script: 'signin.js', clock: 'gate', styles: ['base', 'gate'] },
  login: { Page: Login, live: true, first: '/api/demo', title: '로그인', script: 'login.jsx', clock: 'gate', styles: ['base', 'gate'] },
  arrive: { Page: Arrive, title: '로그인', inline: 'arrive.js', secret: true, styles: ['base', 'gate'] },
  profile: { Page: Profile, live: true, first: '/api/me', title: '투자성향', script: 'profile.jsx', clock: 'gate', styles: ['base', 'gate'] },
  survey: { Page: Survey, live: true, first: '/api/survey', title: '투자성향 알아보기', script: 'survey.jsx', clock: 'gate', styles: ['base', 'gate'] },
  chat: { Page: Chat, live: true, first: '/api/chat', title: '상담', script: 'chat.jsx', room: true, styles: ['base', 'chat'] },
  privacy: { Page: Privacy, title: '개인정보 처리방침', clock: 'gate', styles: ['base', 'gate', 'foot'] },
  notice: { Page: Notice, title: '이용 안내', clock: 'gate', styles: ['base', 'gate', 'foot'] },
  funds: { Page: Funds, live: true, first: '/api/funds', title: '수록 펀드 찾기', script: 'funds.jsx', styles: ['base', 'foot', 'funds'] },
};
