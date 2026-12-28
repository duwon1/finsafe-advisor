import assert from 'node:assert/strict';
import test from 'node:test';
import { start, survey } from '../src/pages/survey.js';

const questions = [{ text: '나이', options: ['가', '나'], many: false }, { text: '경험', options: ['가', '나', '다'], many: true }, { text: '목적', options: ['가', '나'], many: false }];
const play = (...acts) => acts.reduce(survey, start);
const open = { type: 'open', questions }, pick = i => ({ type: 'pick', i }), next = { type: 'next' }, before = { type: 'before' };

test('하나만 고르는 문항은 누르면 다음으로 간다', () => {
  const s = play(open, pick(1));
  assert.deepEqual([s.view, s.at, s.given], ['question', 1, [[1]]]);
});
test('여럿 고르는 문항은 켜고 끄다가 다음을 눌러야 간다', () => {
  const s = play(open, pick(0), pick(2), pick(0), pick(1), pick(1), pick(0));
  assert.deepEqual([s.at, s.chosen], [1, [2]]);
  assert.deepEqual(play(open, pick(0), pick(2), pick(0), next).given[1], [0, 2]);   // 누른 차례가 아니라 보기의 차례로 적는다
});
test('이전으로 가면 골랐던 것이 남아 있다', () => {
  const s = play(open, pick(1), before);
  assert.deepEqual([s.at, s.chosen], [0, [1]]);
});
test('마지막 답 뒤에는 검토한다', () => {
  assert.equal(play(open, pick(0), pick(0), next, pick(1)).view, 'review');
});
test('검토에서 고치면 그 문항만 바뀌고 검토로 돌아온다', () => {
  const done = [open, pick(0), pick(0), next, pick(1)];
  const s = play(...done, { type: 'fix', n: 2 }, pick(0));
  assert.deepEqual([s.view, s.fixing, s.given], ['review', false, [[0], [0], [0]]]);
  const kept = play(...done, { type: 'fix', n: 1 }, pick(2), before);   // 취소하면 그대로다
  assert.deepEqual([kept.view, kept.given[1]], ['review', [0]]);
});
test('다시 하면 처음부터 비운다', () => {
  const s = play(open, pick(0), pick(0), next, pick(1), { type: 'result', result: { risk_type: '안정형' } }, { type: 'again' });
  assert.deepEqual([s.view, s.at, s.given, s.chosen], ['question', 0, [], []]);
});
