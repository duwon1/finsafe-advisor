import { Brand } from './Brand.jsx';

/** 상품이 어디서 왔는지. 글이 고정된 화면에서는 서버가 지금 쓰는 상품에 맞춰 바꿔 보낸다(app/pages.py). */
export const NOTE = '여기 나오는 상품은 실제로 판매하는 상품이 아닙니다.';
export const ISSUES = 'https://github.com/duwon1/finsafe-advisor/issues';

/** 화면 맨 아래. 메인, 개인정보, 이용 안내, 수록 펀드 찾기가 함께 쓴다. 꼭 보여야 하는 것만 두고, 자세한 것은 이용 안내(pages/Notice.jsx)에 적는다. */
export const Foot = ({ note = NOTE }) => (
  <footer className="site-foot">
    <div className="ways"><Brand /><nav aria-label="안내"><a href="/funds">수록 펀드 찾기</a><a href="/notice">이용 안내</a><a href="/privacy"><b>개인정보 처리방침</b></a><a href={ISSUES}>문의</a></nav></div>
    <p>펀드는 예금자보호법에 따라 보호되지 않으며, 원금 손실이 발생할 수 있습니다. {note}</p>
    <p>핀세이프는 금융회사가 아니며 개인이 만들어 운영합니다.</p>
    <p className="copy">© 2026 핀세이프</p>
  </footer>
);
