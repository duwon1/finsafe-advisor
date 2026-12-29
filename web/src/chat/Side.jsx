const day = iso => new Date(iso).toLocaleString('ko-KR', { month: 'long', day: 'numeric', hour: 'numeric', minute: '2-digit' });
export { day };

/** 메뉴: 회원, 지난 상담, 내 정보. busy: 답을 만드는 동안에는 상담을 바꾸거나 지우지 않는다. */
export function Side({ ref, me, talks, reading, busy, onOpen, onDelete, onSignOut, onLeave }) {
  return (
    <aside className="side" id="side" tabIndex={-1} aria-label="메뉴" ref={ref}>
      <div className="who"><b>{me?.label}</b><button onClick={onSignOut}>로그아웃</button></div>
      <h2>지난 상담</h2>
      <div className="talks">
        {talks && talks.map(t => (
          <div key={t.chat_id} className="talk">
            <button className="open" aria-current={t.chat_id === reading ? 'true' : undefined} disabled={busy} onClick={() => onOpen(t)}><span>{t.title}</span><small>{day(t.created_at)}</small></button>
            <button className="delete" aria-label={`'${t.title}' 상담 삭제`} disabled={busy} onClick={() => onDelete(t)}><svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true"><path d="M2 4.5h14M6.5 4.5v-2h5v2M4 4.5l.8 11h8.4l.8-11M7.3 7.5v5M10.7 7.5v5" /></svg></button>
          </div>
        ))}
        {talks && !talks.length && <p>지난 상담이 없습니다</p>}
        {talks === false && <p>지난 상담을 불러오지 못했습니다</p>}
      </div>
      <nav className="mine" aria-label="내 정보"><a href="/profile?change">투자성향 다시 확인하기</a><a href="/privacy">개인정보 처리방침</a><button hidden={!me?.member} onClick={onLeave}>탈퇴하기</button></nav>
    </aside>
  );
}
