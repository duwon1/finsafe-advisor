// 쉬던 AI 서버 미리 깨우기. AI 서버는 마지막 답 뒤 1분이면 잠들고(deploy/modal_ollama.py의 IDLE), 다시 켜지는 데 시간이 걸린다.
const NAP = 40_000;   // 답이 온 뒤 이만큼은 켜져 있다고 믿는다
const SULK = 60_000;   // 깨우지 못했으면 이만큼은 다시 부르지 않는다. 글자를 칠 때마다 부르지 않게

/** ring: 서버에 깨워 달라고 하는 일. rouse: 화면을 열거나 말을 쓰거나 보낼 때 부른다. 켜지기를 기다려야 하면 Promise를, 아니면 null을 준다. stay: 방금 답이 왔다. */
export function waker(ring, now = Date.now) {
  let until = -Infinity, ringing = null;   // until: 이때까지는 부르지 않는다
  const calm = ms => { until = now() + ms; };
  return {
    stay: () => calm(NAP),
    rouse: () => ringing ??= now() < until ? null : ring().then(({ awake }) => calm(awake ? NAP : SULK), () => calm(SULK)).finally(() => { ringing = null; }),   // 못 깨워도 상담은 할 수 있다
  };
}
