import assert from 'node:assert/strict';
import test from 'node:test';
import { waker } from '../src/chat/awake.js';

const MINUTE = 60_000;
function bench(answer = { awake: true }) {
  let time = 0, rung = 0;
  const ring = async () => { rung += 1; if (answer instanceof Error) throw answer; return answer; };
  return { ai: waker(ring, () => time), pass: ms => { time += ms; }, rung: () => rung };
}

test('화면을 열면 한 번만 깨우고, 켜지면 더 부르지 않는다', async () => {
  const { ai, rung } = bench();
  await Promise.all([ai.rouse(), ai.rouse()]);
  assert.equal(rung(), 1);
  assert.equal(ai.rouse(), null);   // 기다릴 것이 없다
  assert.equal(rung(), 1);
});

test('오래 쉬었으면 말을 쓰기 시작할 때 다시 깨운다', async () => {
  const { ai, pass, rung } = bench();
  await ai.rouse();
  pass(MINUTE / 2); ai.stay();   // 답이 왔다
  pass(MINUTE / 2); assert.equal(ai.rouse(), null);
  pass(MINUTE / 2); await ai.rouse();
  assert.equal(rung(), 2);
});

test('깨우지 못했으면 글자를 칠 때마다 다시 부르지 않고, 1분 뒤에 다시 부른다', async () => {
  for (const answer of [{ awake: false }, new TypeError('끊김')]) {
    const { ai, pass, rung } = bench(answer);
    await ai.rouse();
    for (let n = 0; n < 30; n++) await ai.rouse();
    assert.equal(rung(), 1);
    pass(MINUTE); await ai.rouse();
    assert.equal(rung(), 2);
  }
});
