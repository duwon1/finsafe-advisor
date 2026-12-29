import assert from 'node:assert/strict';
import { test } from 'node:test';
import { back } from '../src/parts/go.js';

test('이 사이트의 앞 화면이 없으면 정해 둔 화면으로 간다', () => {
  let went = 0;
  globalThis.location = { href: '/survey' };
  globalThis.history = { state: null, back: () => { went += 1; } };
  back('/profile'); assert.deepEqual([location.href, went], ['/profile', 0]);
  location.href = '/survey'; history.state = { at: 1 };
  back('/profile'); assert.deepEqual([location.href, went], ['/survey', 1]);
});
