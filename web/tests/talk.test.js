import assert from 'node:assert/strict';
import test from 'node:test';
import { customer, marks, start, talk } from '../src/chat/talk.js';

const ai = (text, more = {}) => ({ role: 'AI', text, cards: [], sources: [], options: [], summary: null, ...more });
const two = ai('추천해요', { cards: [{ product_id: 'F-1' }, { product_id: 'F-2' }] });
const loaded = (messages, more = {}) => talk(start, { type: 'loaded', messages, suggestions: [], choosable: [], busy: false, talks: [], ...more });
const look = (messages, more = {}) => marks({ ...loaded(messages, more), ...more.now });

test('권한 상품은 마지막에 권한 것만, 서버가 고를 수 있다고 한 것만 고른다', () => {
  const seen = look([ai('인사'), two, customer('다시'), two], { choosable: ['F-2'] });
  assert.deepEqual(seen.map(m => m.canPick), [[], [], [], ['F-2']]);
});
test('답을 만드는 동안과 지난 상담에서는 아무것도 고를 수 없다', () => {
  const asks = ai('질문', { options: ['네', '아니요'] });
  assert.deepEqual(look([two, asks], { choosable: ['F-1'], busy: true }).map(m => [m.canPick, m.canAnswer]), [[[], false], [[], false]]);
  assert.deepEqual(look([two, asks], { choosable: ['F-1'], now: { past: { messages: [two, asks] } } }).map(m => [m.canPick, m.canAnswer]), [[[], false], [[], false]]);
});
test('보기는 마지막 말이 물을 때만 고를 수 있고, 고른 것이 남는다', () => {
  const asks = ai('질문', { options: ['네', '아니요'] });
  assert.deepEqual(look([asks]).map(m => [m.canAnswer, m.answered]), [[true, null]]);
  assert.deepEqual(look([asks, customer('아니요'), ai('맞아요')]).map(m => [m.canAnswer, m.answered]), [[false, '아니요'], [false, null], [false, null]]);
  assert.equal(look([asks, ai('잠깐만요'), customer('네')])[0].answered, null);   // 바로 다음에 한 말만 답으로 본다
});
test('상담을 정리하면 바로 앞에 권한 상품 가운데 고른 것에 표시한다', () => {
  const done = ai('정리했어요', { summary: { product_id: 'F-2' } });
  assert.deepEqual(look([two, two, done]).map(m => m.chosen), [null, 'F-2', null]);
});
test('말하면 고객의 말과 기다리는 말풍선이 생기고, 잘못된 알림은 사라진다', () => {
  let s = talk(loaded([ai('인사')]), { type: 'notice', words: '끊겼어요', problem: true });
  s = talk(talk(s, { type: 'notice', words: '넣었어요' }), { type: 'asked', words: '추천해 줘', doing: '확인하고 있어요' });
  assert.deepEqual([s.messages.length, s.messages[1].text, s.busy, s.live.words, s.notices.map(n => n.words)], [2, '추천해 줘', true, '확인하고 있어요', ['넣었어요']]);
  const told = talk(s, { type: 'answered', messages: [ai('답')], suggestions: ['더'], choosable: [] });
  assert.deepEqual([told.messages.length, told.busy, told.live, told.suggestions], [3, false, null, ['더']]);
  assert.deepEqual([talk(s, { type: 'unsaid' }).messages.length, talk(s, { type: 'unsaid' }).busy], [1, true]);   // 서버에 물어볼 때까지는 잠근 채로 둔다
});
test('답을 만드는 동안 새로 열면 기다리던 말이 보인다', () => {
  const s = loaded([ai('인사')], { busy: true, pending: '추천해 줘' });
  assert.deepEqual([s.messages.at(-1).text, s.live.words], ['추천해 줘', '답변 준비 중']);
});
test('목록만 받지 못했으면 대화는 보여 주고 목록 자리에 알린다', () => {
  assert.equal(loaded([ai('인사')], { talks: null }).talks, false);
  assert.equal(start.talks, null);   // 아직 받지 않은 것과 다르다
});
test('답을 만드는 동안에는 지난 상담 목록을 그대로 둔다', () => {
  const s = talk(loaded([ai('인사')], { talks: [{ chat_id: 'a' }] }), { type: 'loaded', messages: [ai('인사')], suggestions: [], choosable: [], busy: true, pending: null, talks: null });
  assert.deepEqual(s.talks, [{ chat_id: 'a' }]);
});
test('지운 상담만 목록에서 빠지고 대화는 그대로다', () => {
  const s = talk(loaded([ai('인사')], { talks: [{ chat_id: 'a' }, { chat_id: 'b' }] }), { type: 'deleted', chat_id: 'a' });
  assert.deepEqual([s.talks, s.messages.length], [[{ chat_id: 'b' }], 1]);
});
