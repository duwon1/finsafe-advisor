import { Brand } from './Brand.jsx';

/** 화면 맨 아래. 메인, 개인정보, 수록 펀드 찾기가 함께 쓴다. note: 상품이 어디서 왔는지. 글이 고정된 화면에서는 서버가 지금 쓰는 상품에 맞춰 바꿔 보낸다(app/pages.py). */
export const Foot = ({ note = '여기 나오는 상품은 실제로 판매하는 상품이 아닙니다.' }) => (
  <footer className="site-foot">
    <div className="ways">
      <div><Brand /><p>투자성향에 맞는 금융상품을 찾아 비교하는 AI 서비스입니다. 개인이 만들어 운영합니다.</p></div>
      <nav aria-label="서비스"><h2>서비스</h2><ul><li><a href="/login">추천받기</a></li><li><a href="/funds">수록 펀드 찾기</a></li></ul></nav>
      <nav aria-label="안내"><h2>안내</h2><ul><li><a href="/privacy"><b>개인정보 처리방침</b></a></li><li><a href="https://github.com/duwon1/finsafe-advisor/issues">문의</a></li></ul></nav>
    </div>
    <div className="law">
      <p>펀드는 예금자보호법에 따라 보호되지 않습니다. 원금 손실이 발생할 수 있으며, 손실은 투자자에게 귀속됩니다.</p>
      <p>핀세이프는 금융회사가 아니며 가입과 결제를 제공하지 않습니다. AI 답변은 틀릴 수 있으므로 가입하기 전에 투자설명서를 확인하세요.</p>
      <p>{note}</p>
    </div>
    <p className="copy">© 2026 핀세이프</p>
  </footer>
);
