// 서버 부르기. 화면은 모두 이 파일로만 서버에 말한다.
import { go } from './go.js';

export const LOST = '연결이 끊겼습니다. 잠시 후 다시 시도해 주세요.';
const AWAY = { 401: '/login', 403: '/profile' };   // 로그인이 끝났거나, 투자성향을 먼저 확인해야 한다

/** 잘되면 응답을 준다. 안되면 고객에게 보여 줄 까닭을 담아 던진다. 로그인이 끝났으면 화면을 옮기고, 부른 쪽은 더 하지 않는다. stay: 옮기지 않고 까닭을 던진다. */
export async function call(url, body, { stay = false } = {}) {
  const r = await fetch(url, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  if (r.ok) return r;
  if (!stay && AWAY[r.status]) { go(AWAY[r.status]); return new Promise(() => {}); }
  const { detail } = await r.json().catch(() => ({}));
  throw new Error(typeof detail === 'string' ? detail : '');
}
export const ask = async (...args) => (await call(...args)).json();

/** 고객에게 보여 줄 까닭. fetch는 서버에 닿지 못하면 TypeError를 던진다. */
export const told = (error, otherwise = LOST) => error instanceof TypeError || !error.message ? otherwise : error.message;

/** 한 줄에 JSON 하나씩 오는 응답을 하나씩 준다. */
export async function* lines(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();   // 스트림을 for await로 읽지 못하는 브라우저가 있다
  for (let rest = '', part; !(part = await reader.read()).done;) {
    const all = (rest + part.value).split('\n');
    rest = all.pop();
    for (const line of all) yield JSON.parse(line);
  }
}

/** 발표용 주소(?demo)를 다음 화면까지 가져간다. */
export const demo = () => new URLSearchParams(location.search).has('demo');
export const keep = path => path + (demo() ? '?demo' : '');
