import { Brand } from '../parts/Brand.jsx';

const STEPS = [
  ['투자성향 확인', '진단 결과를 알면 바로 선택하고, 모르면 11개 문항으로 확인합니다.'],
  ['조건 입력', '금액과 기간, 원하는 상품을 입력합니다.'],
  ['상품 비교', '투자성향보다 위험한 상품은 제외합니다. 어디에 투자하고 언제 손실이 나는지 나란히 비교합니다.'],
  ['상담 요약', '선택한 상품과 유의 사항, 금융회사에 확인할 내용을 한 장으로 정리합니다.'],
];
const LIMITS = [
  ['가입과 결제 불가', '핀세이프는 추천과 상담만 제공합니다.'],
  ['AI 답변의 한계', 'AI 답변은 틀릴 수 있습니다. 함께 표시되는 상품 설명을 반드시 확인하세요.'],
  ['투자성향 결과는 참고용', '금융회사에서 가입할 때는 투자성향 진단을 다시 받아야 합니다.'],
];
const Start = () => <a className="solid" href="/login">추천받기</a>;
const Rows = ({ title, rows }) => <div><h2>{title}</h2><ol className="rows">{rows.map(([name, words]) => <li key={name}><b>{name}</b><span>{words}</span></li>)}</ol></div>;

/** pose: 시계의 밝기(clock/poses.js) */
const Scene = ({ pose, first, children }) => <section className={first ? 'scene in' : 'scene'} data-pose={pose}><div className="up">{children}</div></section>;

/** 메인 화면. 글이 고정이라 HTML로만 나가고, 움직임은 entries/main.js가 맡는다. */
export function Main() {
  return (
    <>
      {/* 들어와 있으면 서버가 "로그인"을 로그아웃 단추로 바꾸고, 시연을 열었으면 그 앞에 시연 단추를 넣어 보낸다(app/pages.py) */}
      <header className="top"><Brand /><div className="doors"><a className="line" href="/login">로그인</a></div></header>
      <main>
        <Scene pose="hero" first>
          <h1 className="big">내게 맞는 금융상품을<br />AI가 추천합니다</h1>
          <p className="sub">예금, 펀드, 보험 가운데 투자성향에 맞는 상품을 찾아 비교합니다. 금액과 기간을 알려 주세요.</p>
          <div className="acts"><Start /></div>
        </Scene>
        <Scene pose="ask">
          <p className="label">질문 예시</p>
          <p className="big said">퇴직금 3천만 원,<br />3년 동안 어디에 맡길까?</p>
          <p className="sub">조건을 모두 입력하지 않아도 됩니다. 부족한 내용은 AI가 다시 질문합니다.</p>
        </Scene>
        <Scene pose="out">
          <p className="label">추가 질문</p>
          <p className="big">수수료는 얼마고<br />중간에 해지하면?</p>
          <p className="sub">상품 설명에 근거해 답변합니다. 설명에 없는 내용은 금융회사에 확인할 목록으로 정리합니다.</p>
        </Scene>
        <Scene pose="lit">
          <p className="label">선택하기 전에</p>
          <p className="big">언제 손실이 나는지<br />먼저 확인하세요</p>
          <p className="sub">펀드는 원금 손실이 발생할 수 있습니다. 손실이 나는 경우를 질문 하나로 확인하고, 어려우면 다시 설명합니다.</p>
        </Scene>
        <section className="scene how" data-pose="how">
          <Rows title="이용 순서" rows={STEPS} />
          <Rows title="유의 사항" rows={LIMITS} />
          {/* 가운데 문장은 서버가 보여 주는 상품에 맞춰 바꿔 보낸다(app/catalog.py) */}
          <div className="end"><p>개인이 만든 서비스입니다. 여기 나오는 상품은 실제로 판매하는 상품이 아닙니다. <a href="/privacy">개인정보 처리방침</a></p><Start /></div>
        </section>
      </main>
    </>
  );
}
