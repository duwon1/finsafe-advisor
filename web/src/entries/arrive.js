// 구글이 주소의 # 뒤에 붙여 준 것을 꺼내 서버에 낸다. 주소창과 뒤로 가기에 남지 않게 먼저 지운다(브라우저의 방문 기록에는 남는다. 이 토큰만으로는 들어올 수 없다)
// 다른 파일을 기다리지 않게 build.mjs가 이 글을 그대로 HTML에 넣는다. 그래서 아무것도 부르지 않는다
const got = new URLSearchParams(location.hash.slice(1));
history.replaceState(null, '', location.pathname);
const r = await fetch('/auth/callback', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id_token: got.get('id_token') ?? '', error: (got.get('error') ?? '').slice(0, 200) }) }).catch(() => null);
location.replace((await r?.json().catch(() => null))?.to ?? '/login?again');
