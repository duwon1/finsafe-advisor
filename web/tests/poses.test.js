import assert from 'node:assert/strict';
import { test } from 'node:test';
import { POSES, PHONE } from '../src/clock/poses.js';

test('장면이 바뀌어도 카메라는 한 자리에 있고 밝기만 바뀐다', () => {
  for (const [device, own] of [['컴퓨터', {}], ['휴대폰', PHONE]]) {
    const camera = name => { const { eye, turn, f, at, roll, pan } = { ...POSES[name], ...own[name] }; return { eye, turn, f, at, roll, pan }; };
    for (const name of ['ask', 'out', 'lit', 'how', 'gate']) assert.deepEqual(camera(name), camera('hero'), `${device} ${name}`);
  }
});
