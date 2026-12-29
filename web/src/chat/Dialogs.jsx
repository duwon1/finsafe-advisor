/** 물어보고 답을 받는 창. 창 안의 단추 값이 ok일 때만 onOk를 부른다. 여는 쪽은 ref의 요소를 openDialog로 연다. */
function Ask({ ref, name, title, onOk, children }) {
  return (
    <dialog ref={ref} aria-labelledby={name} onClose={e => { if (e.currentTarget.returnValue === 'ok') onOk(new FormData(e.currentTarget.querySelector('form'))); }}>
      <h2 id={name}>{title}</h2>
      {children}
    </dialog>
  );
}
export function openDialog(ref) { ref.current.returnValue = ''; ref.current.showModal(); }   // 지난번 답을 지운다. Esc로 닫으면 그대로 남는 브라우저가 있다

export const Leaving = ({ ref, onOk }) => (
  <Ask ref={ref} name="leaving-title" title="탈퇴하시겠습니까?" onOk={onOk}>
    <p className="notice">투자성향과 지난 상담이 모두 삭제되며 되돌릴 수 없습니다.</p>
    <form method="dialog"><div className="acts"><button className="solid" value="no">취소</button><button className="line" value="ok">탈퇴하기</button></div></form>
  </Ask>
);

/** talk: 지울 상담. */
export const Deleting = ({ ref, talk, onOk }) => (
  <Ask ref={ref} name="deleting-title" title="상담을 삭제하시겠습니까?" onOk={onOk}>
    <p className="notice"><b className="which">{talk?.title}</b>삭제한 상담은 되돌릴 수 없습니다.</p>
    <form method="dialog"><div className="acts"><button className="solid" value="no">취소</button><button className="line" value="ok">삭제하기</button></div></form>
  </Ask>
);

const SAMPLE = '만기 1년 동안 연 3.0%의 정해진 이자를 주는 정기예금이다. 예금자보호법에 따라 원금과 이자를 합해 1인당 1억 원까지 보호된다. 만기 전에 해지하면 이자가 연 0.5%로 줄어든다. 가입 금액은 10만 원부터다.';

/** 발표용. 주소 뒤에 ?demo를 붙였을 때만 열 수 있다. */
export const NewProduct = ({ ref, onOk }) => (
  <Ask ref={ref} name="product-title" title="새 상품 넣기" onOk={onOk}>
    <p className="notice">이 상담에서만 사용합니다. AI는 이 설명을 처음 봅니다.</p>
    <form method="dialog">
      <label className="field">상품 이름<input name="name" defaultValue="든든 정기예금" required /></label>
      <div className="pair"><label className="field">구분<select name="category"><option>예금</option><option>증권</option><option>보험</option></select></label><label className="field">종류<input name="kind" defaultValue="정기예금" required /></label></div>
      <div className="pair"><label className="field">위험등급<select name="grade"><option value="">없음</option>{[1, 2, 3, 4, 5, 6].map(n => <option key={n}>{n}</option>)}</select></label><label className="tick"><input type="checkbox" name="protected" defaultChecked />원금 보장</label></div>
      <label className="field">상품 설명<textarea name="description" rows="5" maxLength="1000" required defaultValue={SAMPLE} /></label>
      <div className="acts"><button className="solid" value="ok">넣기</button><button className="line" value="no" formNoValidate>취소</button></div>
    </form>
  </Ask>
);
