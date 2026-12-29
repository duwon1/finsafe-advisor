import { Brand } from './Brand.jsx';

const REPO = 'https://github.com/duwon1/finsafe-advisor';
const WAYS = [
  ['서비스', [['추천받기', '/login'], ['수록 펀드 찾기', '/funds']]],
  ['안내', [['개인정보 처리방침', '/privacy'], ['문의', `${REPO}/issues`], ['소스 코드', REPO]]],
  ['유관기관', [['금융감독원 전자공시', 'https://dart.fss.or.kr/'], ['금융투자협회 전자공시', 'https://dis.kofia.or.kr/'], ['금융소비자 정보포털 파인', 'https://fine.fss.or.kr/'], ['예금보험공사', 'https://www.kdic.or.kr/']]],
];
const RISKS = [
  '펀드는 예금자보호법에 따라 보호되지 않습니다.',
  '주가, 금리, 환율이 변하거나 투자한 회사의 신용이 나빠지면 원금 전부를 잃을 수도 있습니다. 손실은 투자자가 부담합니다.',
  '과거 수익률은 미래의 수익을 보장하지 않습니다.',
  '보수와 수수료 외에 증권을 사고파는 비용이 더 들 수 있습니다. 세금은 투자자의 상황과 세법에 따라 달라집니다.',
  '가입하기 전에 투자설명서와 약관을 확인하세요. 판매하는 금융회사에서 충분한 설명을 받을 권리가 있습니다.',
];
const TERMS = [
  '핀세이프는 금융회사가 아니며 상품을 판매하지 않습니다. 가입과 결제도 제공하지 않습니다.',
  '추천과 답변은 AI가 만든 참고 정보이며 틀릴 수 있습니다. 투자 여부는 직접 판단해야 합니다.',
  '상품 정보는 실제와 다르거나 늦게 반영될 수 있습니다. 최신 내용은 금융회사에서 확인하세요.',
  '상담할 때 주민등록번호, 계좌번호, 비밀번호는 입력하지 마세요.',
];
const Way = ({ name, to }) => to.startsWith('/') ? <a href={to}>{name}</a> : <a href={to} target="_blank" rel="noreferrer">{name}</a>;
const Notes = ({ title, lines }) => <section><h2>{title}</h2><ul>{lines.map(words => <li key={words}>{words}</li>)}</ul></section>;

/** 화면 맨 아래. 메인, 개인정보, 수록 펀드 찾기가 함께 쓴다. note: 상품이 어디서 왔는지. 글이 고정된 화면에서는 서버가 지금 쓰는 상품에 맞춰 바꿔 보낸다(app/pages.py). */
export const Foot = ({ note = '여기 나오는 상품은 실제로 판매하는 상품이 아닙니다.' }) => (
  <footer className="site-foot">
    <div className="ways">
      <div><Brand /><p>투자성향에 맞는 금융상품을 찾아 비교하는 AI 서비스입니다.</p></div>
      {WAYS.map(([title, links]) => <nav key={title} aria-label={title}><h2>{title}</h2><ul>{links.map(([name, to]) => <li key={name}><Way name={name} to={to} /></li>)}</ul></nav>)}
    </div>
    <div className="law"><Notes title="투자 유의 사항" lines={RISKS} /><Notes title="서비스 이용 안내" lines={TERMS} /></div>
    <section className="from">
      <h2>자료 출처</h2>
      <dl>
        <div><dt>상품 정보</dt><dd>{note}</dd></div>
        <div><dt>AI 학습 자료</dt><dd>상품을 고르는 AI의 학습에 AI Hub(aihub.or.kr)의 「금융상품·서비스 및 소비자 특성 데이터」를 사용했습니다. 이 데이터는 과학기술정보통신부와 한국지능정보사회진흥원의 사업 결과입니다.</dd></div>
      </dl>
    </section>
    <p className="copy">© 2026 핀세이프. 개인이 만들어 운영합니다.</p>
  </footer>
);
