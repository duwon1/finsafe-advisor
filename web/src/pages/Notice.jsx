import { Foot, ISSUES, NOTE } from '../parts/Foot.jsx';
import { Gate } from '../parts/Gate.jsx';

const AGENCIES = [['금융감독원 전자공시', 'https://dart.fss.or.kr/'], ['금융투자협회 전자공시', 'https://dis.kofia.or.kr/'], ['금융소비자 정보포털 파인', 'https://fine.fss.or.kr/'], ['예금보험공사', 'https://www.kdic.or.kr/']];
const ITEMS = [
  ['원금 손실', '펀드는 예금자보호법에 따라 보호되지 않습니다. 주가, 금리, 환율이 변하거나 투자한 회사의 신용이 나빠지면 원금 전부를 잃을 수도 있습니다. 손실은 투자자가 부담합니다.'],
  ['과거 수익률', '과거 수익률은 미래의 수익을 보장하지 않습니다.'],
  ['비용과 세금', '보수와 수수료 외에 증권을 사고파는 비용이 더 들 수 있습니다. 세금은 투자자의 상황과 세법에 따라 달라집니다.'],
  ['가입하기 전에', '투자설명서와 약관을 확인하세요. 판매하는 금융회사에서 충분한 설명을 받을 권리가 있습니다.'],
  ['핀세이프의 역할', '핀세이프는 금융회사가 아니며 상품을 판매하지 않습니다. 가입과 결제도 제공하지 않습니다. 개인이 만들어 운영합니다.'],
  ['AI 답변', '추천과 답변은 AI가 만든 참고 정보이며 틀릴 수 있습니다. 투자 여부는 직접 판단해야 합니다.'],
  ['상품 정보', `${NOTE} 실제와 다르거나 늦게 반영될 수 있으므로 최신 내용은 금융회사에서 확인하세요.`],
  ['AI 학습 자료', '상품을 고르는 AI의 학습에 AI Hub(aihub.or.kr)의 「금융상품·서비스 및 소비자 특성 데이터」를 사용했습니다. 이 데이터는 과학기술정보통신부와 한국지능정보사회진흥원의 사업 결과입니다.'],
  ['유관기관', <ul>{AGENCIES.map(([name, to]) => <li key={name}><a href={to} target="_blank" rel="noreferrer">{name}</a></li>)}</ul>],
  ['문의', <><a href={ISSUES}>GitHub 문의 게시판</a>에 남겨 주세요. 누구나 볼 수 있으므로 개인정보는 적지 마세요.</>],
];

/** 이용 안내. 푸터에 다 적기에는 긴 유의 사항과 자료 출처를 모아 둔다. */
export function Notice() {
  return (
    <>
      <Gate>
        <main className="doc">
          <h1>이용 안내</h1>
          <p className="lead">투자하기 전에 확인할 내용과 핀세이프가 사용하는 자료의 출처를 안내합니다.</p>
          <dl>{ITEMS.map(([name, words]) => <div key={name}><dt>{name}</dt><dd>{words}</dd></div>)}</dl>
        </main>
      </Gate>
      <Foot />
    </>
  );
}
