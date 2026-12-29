const day = iso => new Date(iso).toLocaleString('ko-KR', { month: 'long', day: 'numeric', hour: 'numeric', minute: '2-digit' });
export { day };

/** 메뉴: 회원, 지난 상담, 내 정보. */
export function Side({ ref, busy, me, talks, reading, onRead, onSignOut, onLeave }) {
  return (
    <aside className="side" id="side" tabIndex={-1} aria-label="메뉴" ref={ref}>
      <div className="who"><b>{me?.label}</b><button onClick={onSignOut}>로그아웃</button></div>
      <h2>지난 상담</h2>
      <div className="talks">
        {talks && talks.map(t => <button key={t.chat_id} disabled={busy} aria-current={t.chat_id === reading ? 'true' : undefined} onClick={() => onRead(t)}><span>{t.title}</span><small>{day(t.created_at)}</small></button>)}
        {talks && !talks.length && <p>지난 상담이 없습니다</p>}
        {talks === false && <p>지난 상담을 불러오지 못했습니다</p>}
      </div>
      <nav className="mine" aria-label="내 정보"><a href="/profile?change">투자성향 다시 확인하기</a><a href="/privacy">개인정보 처리방침</a><button hidden={!me?.member} onClick={onLeave}>탈퇴하기</button></nav>
    </aside>
  );
}
