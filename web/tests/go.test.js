import assert from 'node:assert/strict';
import { test } from 'node:test';
import { go, through } from '../src/parts/go.js';
import { ask } from '../src/parts/server.js';

test('시계가 없는 화면에서는 보통의 이동이다', () => {
  globalThis.location = { href: '/chat' };
  go('/profile');
  assert.equal(location.href, '/profile');
});

test('시계가 있는 화면에서는 문서를 새로 열지 않고, 로그인이 끝났을 때도 같은 길로 옮긴다', async () => {
  globalThis.location = { href: '/survey' };
  const went = [];
  through(path => went.push(path));
  globalThis.fetch = async () => ({ ok: false, status: 401 });
  await Promise.race([ask('/api/survey'), new Promise(done => setTimeout(done, 20))]);
  assert.deepEqual([went, location.href], [['/login'], '/survey']);
});
