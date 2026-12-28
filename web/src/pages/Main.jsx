const STEPS = [
  ['투자성향 확인', '결과를 알면 고르고, 모르면 질문 11개로 알아봐요.'],
  ['조건 말하기', '금액과 기간, 원하는 상품을 말해 주세요.'],
  ['상품 비교', '투자성향보다 위험한 상품은 빼고 추천해요. 무엇에 투자하는지, 언제 손해가 나는지 비교해 드려요.'],
  ['상담 요약', '고른 상품과 주의할 점, 금융회사에 물어볼 것을 한 장으로 정리해 드려요.'],
];
const LIMITS = [
  ['가입과 결제는 하지 않아요', '핀세이프는 추천과 상담까지만 해요.'],
  ['AI 답변은 틀릴 수 있어요', '답변에 붙은 상품 설명을 꼭 함께 확인하세요.'],
  ['투자성향 결과는 참고용이에요', '금융회사에서 가입할 때는 다시 진단받아야 해요.'],
];
const Start = () => <a className="solid" href="/login">추천받기</a>;
const Rows = ({ title, rows }) => <div><h2>{title}</h2><ol className="rows">{rows.map(([name, words]) => <li key={name}><b>{name}</b><span>{words}</span></li>)}</ol></div>;

/** pose: 시계를 보는 자리(clock/poses.js) */
const Scene = ({ pose, first, children }) => <section className={first ? 'scene in' : 'scene'} data-pose={pose}><div className="up">{children}</div></section>;

/** 메인 화면. 글이 고정이라 HTML로만 나가고, 움직임은 entries/main.js가 맡는다. */
export function Main() {
  return (
    <>
      <header className="top"><a className="brand" href="/">핀세이프</a><a className="line" href="/login">로그인</a></header>
      <main>
        <Scene pose="hero" first>
          <h1 className="big">내게 맞는 금융상품을<br />AI가 추천해 드려요</h1>
          <p className="sub">예금, 펀드, 보험 중에서 내 투자성향에 맞는 상품을 찾아 드려요. 금액과 기간을 알려 주세요.</p>
          <div className="acts"><Start /></div>
        </Scene>
        <Scene pose="ask">
          <p className="label">이렇게 말해 보세요</p>
          <p className="big said">퇴직금 3천만 원을<br />3년 동안 넣고 싶어요</p>
          <p className="sub">조건을 다 적지 않아도 괜찮아요. 더 필요한 건 AI가 물어봐요.</p>
        </Scene>
        <Scene pose="out">
          <p className="label">추천받은 상품이 궁금하면</p>
          <p className="big">수수료는 얼마고<br />중간에 해지하면?</p>
          <p className="sub">상품 설명에서 찾아 바로 답해 드려요. 설명에 없는 내용은 금융회사에 물어볼 목록으로 정리해 드리고요.</p>
        </Scene>
        <Scene pose="lit">
          <p className="label">상품을 고르기 전에</p>
          <p className="big">언제 손해가 나는지도<br />확인하세요</p>
          <p className="sub">펀드는 원금을 잃을 수 있어요. 어떤 때 손해가 나는지 질문 하나로 확인하고, 헷갈리면 다시 설명해 드려요.</p>
        </Scene>
        <section className="scene how" data-pose="how">
          <Rows title="추천받는 순서" rows={STEPS} />
          <Rows title="알아 두세요" rows={LIMITS} />
          {/* 가운데 문장은 서버가 보여 주는 상품에 맞춰 바꿔 보낸다(app/catalog.py) */}
          <div className="end"><p>개인이 만든 서비스예요. 여기 나오는 상품은 실제로 판매하는 상품이 아니에요. <a href="/privacy">개인정보 처리방침</a></p><Start /></div>
        </section>
      </main>
    </>
  );
}
