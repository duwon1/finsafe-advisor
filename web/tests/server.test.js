import assert from 'node:assert/strict';
import test from 'node:test';
import { ask, call, lines, LOST, told } from '../src/parts/server.js';

const reply = (status, body) => { globalThis.fetch = async () => new Response(typeof body === 'string' ? body : JSON.stringify(body), { status }); };
const within = (work, ms = 20) => Promise.race([work, new Promise(ok => setTimeout(ok, ms, '아직'))]);

test('끊어져 온 줄도 하나씩 준다', async () => {
  const bytes = new TextEncoder().encode('{"type":"step","title":"투자성향"}\n{"type":"done"}\n');
  const body = new ReadableStream({ start(c) { for (let i = 0; i < bytes.length; i += 7) c.enqueue(bytes.slice(i, i + 7)); c.close(); } });   // 한글 한 글자의 가운데에서도 끊긴다
  const got = [];
  for await (const line of lines(new Response(body))) got.push(line);
  assert.deepEqual(got, [{ type: 'step', title: '투자성향' }, { type: 'done' }]);
});
test('서버가 준 까닭을 말하고, 글자가 아니면 연결 탓으로 말한다', async () => {
  reply(409, { detail: '아직 답변하고 있어요.' });
  assert.equal(told(await ask('/x').catch(e => e)), '아직 답변하고 있어요.');
  reply(422, { detail: [{ msg: 'field required' }] });
  assert.equal(told(await ask('/x').catch(e => e)), LOST);
  globalThis.fetch = async () => { throw new TypeError('Failed to fetch'); };
  assert.equal(told(await ask('/x').catch(e => e)), LOST);
});
test('로그인이 끝났으면 화면을 옮기고 부른 쪽은 멈춘다', async () => {
  for (const [status, to] of [[401, '/login'], [403, '/profile']]) {
    globalThis.location = {}; reply(status, { detail: null });
    assert.equal(await within(call('/x')), '아직'); assert.equal(location.href, to);
  }
  globalThis.location = {}; reply(401, { detail: '비밀번호가 맞지 않아요.' });
  assert.equal(told(await call('/api/login', {}, { stay: true }).catch(e => e)), '비밀번호가 맞지 않아요.'); assert.equal(location.href, undefined);
});
